"""Utility functions for the agent registry."""

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, overload

from async_lru import alru_cache
from pydantic import BaseModel, Field, create_model

import qcp_adaptive_termination.database as database
import qcp_adaptive_termination.hooks as hooks
from qcp_adaptive_termination.database import MSchema, SchemaEngine
from qcp_adaptive_termination.hooks import HookEvent
from qcp_adaptive_termination.llm import runner
from qcp_adaptive_termination.models import (
    AgentRegistryData,
    AgentRole,
    ColumnDescription,
    DataAgent,
    TableDescription,
)
from qcp_adaptive_termination.observability import context
from qcp_adaptive_termination.observability.discovery_log import get_log


def _missing_comments(
    mschema: MSchema,
) -> tuple[list[str], list[tuple[str, str]], bool]:
    """Return (table_names_missing, (table,col) pairs missing, database_missing)."""

    missing_tables = []
    missing_fields = []

    for table_name, table_info in mschema.tables.items():
        if not table_info.get("comment"):
            missing_tables.append(table_name)

        for col_name, field_info in table_info["fields"].items():
            if not field_info.get("comment"):
                missing_fields.append((table_name, col_name))

    database_missing = not mschema.database_comment

    return missing_tables, missing_fields, database_missing


def _create_database_description_model(
    schema_engine: SchemaEngine,
    missing_tables: list[str],
    missing_fields: list[tuple[str, str]],
    db_missing: bool,
) -> type[BaseModel]:
    """Create a Pydantic model for collecting missing schema descriptions."""
    missing_fields_set = set(missing_fields)

    def create_table_column_model(table_name: str, table_info: dict[str, Any]) -> type[BaseModel] | None:
        """Create a column-description model for one table."""
        fields = {}
        for col_name in table_info["fields"]:
            if (table_name, col_name) in missing_fields_set:
                fields[col_name] = (
                    str,
                    Field(
                        description=f"Natural language description of the column '{col_name}' in table '{table_name}'"
                    ),
                )
        if not fields:
            return None
        return create_model(f"{table_name}ColumnDescriptions", **fields)  # ty: ignore[no-matching-overload]

    schema_dict: dict[str, Any] = {}
    for table_name, table_info in schema_engine.mschema.tables.items():
        col_model = create_table_column_model(table_name, table_info)
        if col_model is not None:
            schema_dict[table_name] = (col_model, Field(...))

    if missing_tables:
        table_desc_fields = {
            table_name: (
                str,
                Field(description=f"Natural language description of the table '{table_name}'"),
            )
            for table_name in missing_tables
        }
        TableDescriptionsModel = create_model(  # ty: ignore[no-matching-overload]
            "TableDescriptionsModel",
            **table_desc_fields,  # type: ignore[reportArgumentType, reportCallIssue]
        )
        schema_dict["table_descriptions"] = (TableDescriptionsModel, Field(...))

    if db_missing:
        schema_dict["database_description"] = (
            str,
            Field(description="Natural language description of the whole database"),
        )

    return create_model("DatabaseDescriptionModel", **schema_dict)


def _load_schema_engine(
    data_agent: DataAgent, schema_description_mode: Literal["scoped", "unscoped"] = "scoped"
) -> SchemaEngine:
    """Create a SchemaEngine for the given data agent."""
    return SchemaEngine(
        database.get_database_engine(data_agent),
        db_name=data_agent.name,
        schema_description_mode=schema_description_mode,
    )


@hooks.hook(HookEvent.DISCOVERY_DATA_AGENT_SCHEMA_DESCRIPTION)
async def _describe_schema_via_llm(
    data_agent: DataAgent,
    schema_engine: SchemaEngine,
    missing_tables: list[str],
    missing_fields: list[tuple[str, str]],
    db_missing: bool,
):
    """Fill missing schema comments via the LLM (overridable)."""
    m_schema_without_comments = schema_engine.mschema.to_mschema(include_db_id=False)
    DatabaseDescriptionModel = _create_database_description_model(
        schema_engine, missing_tables, missing_fields, db_missing
    )
    run_result = await runner.run_llm(
        role=AgentRole.DISCOVERY_DATA_AGENT_SCHEMA_DESCRIPTION,
        agent_name=data_agent.name,
        prompt_parameters={
            "m_schema_without_comments": m_schema_without_comments,
        },
        output_type=DatabaseDescriptionModel,
    )
    if log := get_log():
        log.schema_description(data_agent.name, run_result)
    result: Any = run_result.output

    missing_fields_set = set(missing_fields)
    for table_name, table_info in schema_engine.mschema.tables.items():
        col_model = getattr(result, table_name, None)
        if col_model is not None:
            for col_name, field_info in table_info["fields"].items():
                if (table_name, col_name) in missing_fields_set:
                    field_info["comment"] = getattr(col_model, col_name)

    if missing_tables:
        table_desc_result = getattr(result, "table_descriptions", None)
        if table_desc_result is not None:
            for table_name in missing_tables:
                schema_engine.mschema.tables[table_name]["comment"] = getattr(table_desc_result, table_name)

    if db_missing:
        schema_engine.mschema.database_comment = result.database_description


@hooks.hook(HookEvent.DISCOVERY_LOAD_REGISTRY_DATA)
async def load_registry_data(data_agent: DataAgent) -> AgentRegistryData:
    """Load and build the registry data for a data agent."""
    data_dir = context.get_data_dir()
    if data_dir is None:
        raise RuntimeError("data_dir context not set. Use data_context() or pipeline_context(data_dir=...).")
    resolved_path = str((Path(data_dir) / data_agent.path).resolve())
    mode = context.get_config().schema_description_mode
    return await _load_registry_data(data_agent, mode, resolved_path)


@alru_cache(maxsize=None)
async def _load_registry_data(
    data_agent: DataAgent, schema_description_mode: Literal["scoped", "unscoped"], resolved_path: str
) -> AgentRegistryData:
    """Cache registry data by agent, selected descriptions, and absolute database path."""
    resolved_agent = data_agent.model_copy(update={"path": resolved_path})
    schema_engine = await asyncio.to_thread(_load_schema_engine, resolved_agent, schema_description_mode)

    missing_tables, missing_fields, db_missing = _missing_comments(schema_engine.mschema)
    needs_llm = missing_tables or missing_fields or db_missing

    if schema_description_mode == "unscoped" and needs_llm:
        raise ValueError(
            f"Incomplete unscoped schema descriptions for {resolved_path}: "
            f"missing tables={missing_tables}, columns={missing_fields}, database={db_missing}"
        )

    if needs_llm:
        logging.debug(f"{data_agent.name} Missing comments detected, invoking LLM for database description")
        await _describe_schema_via_llm(data_agent, schema_engine, missing_tables, missing_fields, db_missing)
    else:
        logging.debug(f"{data_agent.name} Skipping LLM call for database description, all comments present")

    natural_language_description = schema_engine.mschema.database_comment

    individual_descriptions = {
        table_name: TableDescription(
            table_name=table_name,
            natural_language_description=schema_engine.mschema.tables[table_name].get("comment", ""),
            technical_description=table_mschema,
            columns={
                col_name: ColumnDescription(
                    column_name=col_name,
                    natural_language_description=schema_engine.mschema.tables[table_name]["fields"][col_name].get(
                        "comment", ""
                    ),
                    technical_description=field_mschema,
                )
                for col_name, field_mschema in schema_engine.mschema.field_mschema(table_name).items()
            },
        )
        for table_name, table_mschema in schema_engine.mschema.table_mschema().items()
    }

    return AgentRegistryData(
        natural_language_description=natural_language_description,
        technical_description=schema_engine.mschema.to_mschema(),
        query_capabilities=["Text-to-SQL"],
        individual_descriptions=individual_descriptions,
    )


@overload
def map_entries[T](data_agents: list[AgentRegistryData], mapping: Callable[[AgentRegistryData], T]) -> list[T]: ...
@overload
def map_entries[T](data_agents: AgentRegistryData, mapping: Callable[[AgentRegistryData], T]) -> T: ...
def map_entries(data_agents, mapping):
    """Apply a mapping to single or multiple registry entries."""
    if isinstance(data_agents, list):
        return [mapping(agent) for agent in data_agents]
    return mapping(data_agents)
