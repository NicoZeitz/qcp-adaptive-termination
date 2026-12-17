"""Utility functions for the agent registry."""

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, overload

from async_lru import alru_cache
from pydantic import BaseModel, ConfigDict, Field, create_model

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

_SCHEMA_DESCRIPTION_BATCH_SIZE = 10
_SCHEMA_DESCRIPTION_SEMAPHORE: asyncio.Semaphore | None = None
_SCHEMA_DESCRIPTION_LOOP: asyncio.AbstractEventLoop | None = None


def _schema_description_semaphore() -> asyncio.Semaphore:
    """Return the process-wide semaphore, refreshing it after an event-loop change."""
    global _SCHEMA_DESCRIPTION_LOOP, _SCHEMA_DESCRIPTION_SEMAPHORE
    loop = asyncio.get_running_loop()
    if _SCHEMA_DESCRIPTION_LOOP is not loop:
        if _SCHEMA_DESCRIPTION_SEMAPHORE is not None and _SCHEMA_DESCRIPTION_SEMAPHORE.locked():
            raise RuntimeError("Schema descriptions cannot span multiple active event loops")
        _SCHEMA_DESCRIPTION_LOOP = loop
        _SCHEMA_DESCRIPTION_SEMAPHORE = asyncio.Semaphore(1)
    assert _SCHEMA_DESCRIPTION_SEMAPHORE is not None
    return _SCHEMA_DESCRIPTION_SEMAPHORE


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


def _dynamic_field_names(names: list[str], prefix: str) -> dict[str, str]:
    """Map SQL names that Pydantic cannot safely use to collision-free internals."""

    def is_safe(name: str) -> bool:
        return not name.startswith("_") and not hasattr(BaseModel, name)

    used = {name for name in names if is_safe(name)}
    result: dict[str, str] = {}
    for index, name in enumerate(names):
        internal_name = name
        if not is_safe(name):
            internal_name = f"qcp_{prefix}_{index}"
            suffix = 1
            while internal_name in used:
                internal_name = f"qcp_{prefix}_{index}_{suffix}"
                suffix += 1
        used.add(internal_name)
        result[name] = internal_name
    return result


def _create_database_description_model(
    schema_engine: SchemaEngine,
    missing_tables: list[str],
    missing_fields: list[tuple[str, str]],
    db_missing: bool,
) -> type[BaseModel]:
    """Create a description model while preserving arbitrary SQL names as aliases."""
    missing_fields_set = set(missing_fields)
    table_names = list(schema_engine.mschema.tables)
    table_field_names = _dynamic_field_names(table_names, "table")

    def create_table_column_model(table_name: str, table_info: dict[str, Any]) -> type[BaseModel] | None:
        """Create a column-description model for one table."""
        fields = {}
        column_names = list(table_info["fields"])
        column_field_names = _dynamic_field_names(column_names, "column")
        for col_name in column_names:
            if (table_name, col_name) in missing_fields_set:
                field_name = column_field_names[col_name]
                alias = {"alias": col_name} if field_name != col_name else {}
                fields[field_name] = (
                    str,
                    Field(
                        ...,
                        description=f"Natural language description of the column '{col_name}' in table '{table_name}'",
                        **alias,
                    ),
                )
        if not fields:
            return None
        return create_model(  # ty: ignore[no-matching-overload]
            f"{table_name}ColumnDescriptions",
            __config__=ConfigDict(validate_by_name=True),
            **fields,
        )

    schema_dict: dict[str, Any] = {}
    for table_name, table_info in schema_engine.mschema.tables.items():
        col_model = create_table_column_model(table_name, table_info)
        if col_model is not None:
            field_name = table_field_names[table_name]
            field = Field(..., alias=table_name) if field_name != table_name else Field(...)
            schema_dict[field_name] = (col_model, field)

    if missing_tables:
        missing_tables_set = set(missing_tables)
        table_desc_fields = {}
        for table_name in table_names:
            if table_name in missing_tables_set:
                field_name = table_field_names[table_name]
                alias = {"alias": table_name} if field_name != table_name else {}
                table_desc_fields[field_name] = (
                    str,
                    Field(
                        ...,
                        description=f"Natural language description of the table '{table_name}'",
                        **alias,
                    ),
                )
        TableDescriptionsModel = create_model(  # ty: ignore[no-matching-overload]
            "TableDescriptionsModel",
            __config__=ConfigDict(validate_by_name=True),
            **table_desc_fields,  # type: ignore[reportArgumentType, reportCallIssue]
        )
        schema_dict["table_descriptions"] = (TableDescriptionsModel, Field(...))

    if db_missing:
        schema_dict["database_description"] = (
            str,
            Field(description="Natural language description of the whole database"),
        )

    return create_model(  # ty: ignore[no-matching-overload]
        "DatabaseDescriptionModel",
        __config__=ConfigDict(validate_by_name=True),
        **schema_dict,
    )


def _model_value_by_alias(model: BaseModel | None, alias: str) -> Any:
    """Read a dynamic model field by its external SQL identifier."""
    if model is None:
        return None
    for field_name, field_info in type(model).model_fields.items():
        if (field_info.alias or field_name) == alias:
            return getattr(model, field_name)
    return None


def _validated_description(value: Any, subject: str) -> str:
    """Return a normalized non-empty LLM description."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Empty schema description returned for {subject}")
    return value.strip()


def _chunks[T](values: list[T], size: int = _SCHEMA_DESCRIPTION_BATCH_SIZE) -> list[list[T]]:
    """Split values into stable bounded batches."""
    return [values[index : index + size] for index in range(0, len(values), size)]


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
    """Fill, checkpoint, and resume missing schema comments in bounded LLM batches."""
    del missing_tables, missing_fields, db_missing

    async with _schema_description_semaphore():
        # Recompute after waiting: another invocation or an earlier partial run may
        # already have persisted some of the requested descriptions.
        missing_tables, missing_fields, db_missing = _missing_comments(schema_engine.mschema)
        missing_table_set = set(missing_tables)
        missing_columns_by_table: dict[str, list[str]] = {}
        for table_name, column_name in missing_fields:
            missing_columns_by_table.setdefault(table_name, []).append(column_name)

        comments_path = getattr(schema_engine, "comments_path", None)
        identity_path = str(comments_path) if comments_path is not None else data_agent.path
        database_identity = f"{data_agent.name} ({identity_path})"
        logged_schema_batch = False
        print(
            f"[schema-comments] {database_identity}: starting/resuming with "
            f"{len(missing_tables)} tables, {len(missing_fields)} columns, "
            f"database_description={'yes' if db_missing else 'no'}",
            flush=True,
        )

        async def run_batch(
            *,
            task: str,
            schema_context: str,
            batch_tables: list[str],
            batch_fields: list[tuple[str, str]],
            include_database: bool = False,
        ) -> BaseModel:
            nonlocal logged_schema_batch
            output_model = _create_database_description_model(
                schema_engine, batch_tables, batch_fields, include_database
            )
            run_result = await runner.run_llm(
                role=AgentRole.DISCOVERY_DATA_AGENT_SCHEMA_DESCRIPTION,
                agent_name=data_agent.name,
                prompt_parameters={
                    "database_identity": database_identity,
                    "description_task": task,
                    "schema_context": schema_context,
                },
                output_type=output_model,
            )
            # One bounded sample per agent is sufficient for diagnostics and avoids
            # retaining thousands of TACO prompts and results in the discovery log.
            if not logged_schema_batch and (log := get_log()):
                log.schema_description(data_agent.name, run_result)
                logged_schema_batch = True
            return run_result.output

        def persist(
            *,
            database_comment: str | None = None,
            table_comments: dict[str, str] | None = None,
            column_comments: dict[str, dict[str, str]] | None = None,
        ) -> None:
            persist_comments = getattr(schema_engine, "persist_sqlite_comments", None)
            if persist_comments is not None:
                persist_comments(
                    database_comment=database_comment,
                    table_comments=table_comments,
                    column_comments=column_comments,
                )

        pending_tables = [
            table_name
            for table_name in schema_engine.mschema.tables
            if table_name in missing_table_set or table_name in missing_columns_by_table
        ]
        for table_index, table_name in enumerate(pending_tables, start=1):
            table_info = schema_engine.mschema.tables[table_name]
            missing_columns = missing_columns_by_table.get(table_name, [])
            column_batches = _chunks(missing_columns)
            if not column_batches and table_name in missing_table_set:
                column_batches = [[]]

            for batch_index, column_batch in enumerate(column_batches):
                include_table = table_name in missing_table_set and batch_index == 0
                context_columns = column_batch or list(table_info["fields"])[:_SCHEMA_DESCRIPTION_BATCH_SIZE]
                schema_context = schema_engine.mschema.single_table_mschema(
                    table_name, selected_columns=[name.lower() for name in context_columns]
                )
                print(
                    f"[schema-comments] {database_identity}: table {table_index}/{len(pending_tables)} "
                    f"{table_name!r}, batch {batch_index + 1}/{len(column_batches)}, "
                    f"columns={len(column_batch)}, table_description={'yes' if include_table else 'no'}",
                    flush=True,
                )
                result = await run_batch(
                    task=(
                        f"Describe the requested table and columns in batch {batch_index + 1}."
                        if include_table
                        else f"Describe the requested columns in batch {batch_index + 1}."
                    ),
                    schema_context=schema_context,
                    batch_tables=[table_name] if include_table else [],
                    batch_fields=[(table_name, column_name) for column_name in column_batch],
                )

                generated_table_comments: dict[str, str] = {}
                if include_table:
                    table_descriptions = getattr(result, "table_descriptions", None)
                    description = _validated_description(
                        _model_value_by_alias(table_descriptions, table_name), f"table {table_name!r}"
                    )
                    generated_table_comments[table_name] = description

                generated_column_comments: dict[str, dict[str, str]] = {}
                if column_batch:
                    column_descriptions = _model_value_by_alias(result, table_name)
                    generated_column_comments[table_name] = {}
                    for column_name in column_batch:
                        description = _validated_description(
                            _model_value_by_alias(column_descriptions, column_name),
                            f"column {table_name!r}.{column_name!r}",
                        )
                        generated_column_comments[table_name][column_name] = description

                persist(
                    table_comments=generated_table_comments,
                    column_comments=generated_column_comments,
                )
                if include_table:
                    table_info["comment"] = generated_table_comments[table_name]
                for column_name, description in generated_column_comments.get(table_name, {}).items():
                    table_info["fields"][column_name]["comment"] = description
                print(
                    f"[schema-comments] {database_identity}: persisted table {table_name!r}, "
                    f"batch {batch_index + 1}/{len(column_batches)} to {identity_path}",
                    flush=True,
                )

        if db_missing:
            descriptions = [
                f"{table_name}: {table_info.get('comment', '')}"
                for table_name, table_info in schema_engine.mschema.tables.items()
            ] or ["No tables are present."]
            level = 0
            while True:
                description_batches = _chunks(descriptions)
                summaries = []
                final_level = len(description_batches) == 1
                for batch_index, description_batch in enumerate(description_batches):
                    print(
                        f"[schema-comments] {database_identity}: database summary level {level + 1}, "
                        f"batch {batch_index + 1}/{len(description_batches)}, "
                        f"items={len(description_batch)}, final={'yes' if final_level else 'no'}",
                        flush=True,
                    )
                    result = await run_batch(
                        task=(
                            "Write the final concise description of the whole database."
                            if final_level
                            else "Summarize this group of table descriptions for later composition into the "
                            "whole-database description."
                        ),
                        schema_context="\n".join(description_batch),
                        batch_tables=[],
                        batch_fields=[],
                        include_database=True,
                    )
                    summaries.append(
                        _validated_description(
                            getattr(result, "database_description", None),
                            f"database summary level {level}, batch {batch_index}",
                        )
                    )
                if final_level:
                    database_description = summaries[0]
                    break
                descriptions = [f"Schema group {index + 1}: {summary}" for index, summary in enumerate(summaries)]
                level += 1

            persist(database_comment=database_description)
            schema_engine.mschema.database_comment = database_description
            print(
                f"[schema-comments] {database_identity}: persisted database description to {identity_path}",
                flush=True,
            )

        print(f"[schema-comments] {database_identity}: complete", flush=True)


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
