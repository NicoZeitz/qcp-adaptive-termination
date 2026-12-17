"""Incremental schema descriptions are bounded, serialized, and durable."""

import asyncio
import sqlite3
import stat
from types import SimpleNamespace
from unittest.mock import AsyncMock

import yaml
from pydantic import BaseModel
from sqlalchemy import create_engine

from qcp_adaptive_termination import agent_registry
from qcp_adaptive_termination.agent_registry import utils
from qcp_adaptive_termination.database import MSchema, SchemaEngine
from qcp_adaptive_termination.models import Config, DataAgent
from qcp_adaptive_termination.observability import context


def _result_for(output_type: type[BaseModel]):
    def value(model_type: type[BaseModel]) -> dict:
        payload = {}
        for field_name, field_info in model_type.model_fields.items():
            alias = field_info.alias or field_name
            annotation = field_info.annotation
            if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                payload[alias] = value(annotation)
            else:
                payload[alias] = f"Description for {alias}."
        return payload

    return SimpleNamespace(
        output=output_type.model_validate(value(output_type)),
        cache_hit=False,
        continuation_input=[],
    )


def _memory_engine(column_count: int, *, table_comment: str = "Metrics."):
    mschema = MSchema(db_id="metrics")
    mschema.add_table("metrics", comment=table_comment)
    for index in range(column_count):
        mschema.add_field("metrics", f"column_{index}", "TEXT")
    mschema.database_comment = "Metric database."
    writes = []

    def persist_sqlite_comments(**updates):
        writes.append(updates)

    return SimpleNamespace(
        mschema=mschema,
        comments_path=None,
        persist_sqlite_comments=persist_sqlite_comments,
        writes=writes,
    )


def test_121_columns_are_written_in_batches_of_at_most_10(monkeypatch):
    engine = _memory_engine(121, table_comment="")
    batch_sizes = []
    includes_table_description = []

    async def run_llm(*, output_type, **_kwargs):
        result = _result_for(output_type)
        table = utils._model_value_by_alias(result.output, "metrics")
        batch_sizes.append(len(type(table).model_fields))
        includes_table_description.append(hasattr(result.output, "table_descriptions"))
        return result

    monkeypatch.setattr(utils.runner, "run_llm", run_llm)

    asyncio.run(
        utils._describe_schema_via_llm(
            DataAgent(name="metrics", path="metrics.db"),
            engine,
            [],
            [("metrics", f"column_{index}") for index in range(121)],
            False,
        )
    )

    assert batch_sizes == [10] * 12 + [1]
    assert includes_table_description == [True] + [False] * 12
    assert len(engine.writes) == 13
    assert all(field["comment"] for field in engine.mschema.tables["metrics"]["fields"].values())


def test_concurrent_databases_run_complete_workflows_sequentially(monkeypatch):
    engines = {name: _memory_engine(51) for name in ["first", "second"]}
    active = 0
    maximum_active = 0
    order = []

    async def run_llm(*, agent_name, output_type, **_kwargs):
        nonlocal active, maximum_active
        active += 1
        maximum_active = max(maximum_active, active)
        order.append(agent_name)
        await asyncio.sleep(0)
        active -= 1
        return _result_for(output_type)

    monkeypatch.setattr(utils.runner, "run_llm", run_llm)

    async def run():
        await asyncio.gather(
            *(
                utils._describe_schema_via_llm(
                    DataAgent(name=name, path=f"{name}.db"),
                    engine,
                    [],
                    [("metrics", f"column_{index}") for index in range(51)],
                    False,
                )
                for name, engine in engines.items()
            )
        )

    asyncio.run(run())

    assert maximum_active == 1
    assert order in (
        ["first"] * 6 + ["second"] * 6,
        ["second"] * 6 + ["first"] * 6,
    )


def test_database_description_is_composed_from_bounded_table_groups(monkeypatch):
    mschema = MSchema(db_id="catalog")
    for index in range(121):
        mschema.add_table(f"table_{index}", comment=f"Description of table {index}.")
    writes = []
    engine = SimpleNamespace(
        mschema=mschema,
        comments_path=None,
        persist_sqlite_comments=lambda **updates: writes.append(updates),
    )
    context_sizes = []

    async def run_llm(*, prompt_parameters, output_type, **_kwargs):
        context_sizes.append(len(prompt_parameters["schema_context"].splitlines()))
        return _result_for(output_type)

    monkeypatch.setattr(utils.runner, "run_llm", run_llm)
    asyncio.run(
        utils._describe_schema_via_llm(
            DataAgent(name="catalog", path="catalog.db"), engine, [], [], True
        )
    )

    assert context_sizes == [10] * 12 + [1, 10, 3, 2]
    assert engine.mschema.database_comment
    assert writes == [
        {
            "database_comment": engine.mschema.database_comment,
            "table_comments": None,
            "column_comments": None,
        }
    ]


def test_partial_sidecar_resumes_and_preserves_existing_comments(tmp_path, monkeypatch):
    database_path = tmp_path / "wide.db"
    columns = [f"column_{index}" for index in range(51)]
    with sqlite3.connect(database_path) as connection:
        connection.execute(f"CREATE TABLE items ({', '.join(f'{name} TEXT' for name in columns)})")
    comments_path = database_path.with_suffix(".comments.yaml")
    comments_path.write_text(
        yaml.safe_dump(
            {
                "__database__": "Existing database description.",
                "unknown_top_level": "keep me",
                "items": {"__table__": "Existing table description.", "unknown_column": "keep me too"},
            }
        )
    )
    engine = SchemaEngine(create_engine(f"sqlite:///{database_path}"), db_name="wide")
    calls = 0

    async def fail_second_batch(*, output_type, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TimeoutError("simulated interruption")
        return _result_for(output_type)

    monkeypatch.setattr(utils.runner, "run_llm", fail_second_batch)
    missing = utils._missing_comments(engine.mschema)
    try:
        asyncio.run(utils._describe_schema_via_llm(DataAgent(name="wide", path="wide.db"), engine, *missing))
    except TimeoutError:
        pass
    else:
        raise AssertionError("The simulated second-batch failure was not raised")

    partial = yaml.safe_load(comments_path.read_text())
    assert partial["unknown_top_level"] == "keep me"
    assert partial["items"]["__table__"] == "Existing table description."
    assert partial["items"]["unknown_column"] == "keep me too"
    assert len([name for name in columns if name in partial["items"]]) == 10

    resumed_run = AsyncMock(side_effect=lambda **kwargs: _result_for(kwargs["output_type"]))
    monkeypatch.setattr(utils.runner, "run_llm", resumed_run)
    asyncio.run(utils._describe_schema_via_llm(DataAgent(name="wide", path="wide.db"), engine, *missing))

    completed = yaml.safe_load(comments_path.read_text())
    assert all(completed["items"][name] for name in columns)
    assert stat.S_IMODE(comments_path.stat().st_mode) == 0o664
    reloaded = SchemaEngine(create_engine(f"sqlite:///{database_path}"), db_name="wide")
    assert utils._missing_comments(reloaded.mschema) == ([], [], False)


def test_complete_sidecar_skips_schema_description_llm(tmp_path, monkeypatch):
    database_path = tmp_path / "complete.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE items (_YearMonth TEXT, json TEXT)")
    database_path.with_suffix(".comments.yaml").write_text(
        yaml.safe_dump(
            {
                "__database__": "Complete database.",
                "items": {
                    "__table__": "Complete table.",
                    "_YearMonth": "Reporting month.",
                    "json": "JSON payload.",
                },
            }
        )
    )
    describe = AsyncMock(side_effect=AssertionError("Complete sidecars must not call the LLM"))
    monkeypatch.setattr(utils, "_describe_schema_via_llm", describe)
    utils._load_registry_data.cache_clear()

    async def run():
        with context.data_context(tmp_path), context.config_context(Config()):
            await agent_registry.load(DataAgent(name="complete", path="complete.db"))

    try:
        asyncio.run(run())
    finally:
        utils._load_registry_data.cache_clear()
    describe.assert_not_called()
