"""Dynamic registry models preserve arbitrary SQL identifiers."""

import warnings
from types import SimpleNamespace

from pydantic import Field, create_model

from qcp_adaptive_termination.agent_registry import utils
from qcp_adaptive_termination.llm import runner


def test_dynamic_description_model_preserves_sql_identifiers_as_aliases():
    tables = {
        "_private table": {
            "fields": {
                "_YearMonth": {},
                "value with spaces": {},
            }
        }
    }
    schema_engine = SimpleNamespace(mschema=SimpleNamespace(tables=tables))
    model_type = utils._create_database_description_model(
        schema_engine,
        missing_tables=["_private table"],
        missing_fields=[
            ("_private table", "_YearMonth"),
            ("_private table", "value with spaces"),
        ],
        db_missing=True,
    )

    schema = model_type.model_json_schema()
    assert "_private table" in schema["properties"]
    column_schema = next(
        definition
        for definition in schema["$defs"].values()
        if "_YearMonth" in definition.get("properties", {})
    )
    assert set(column_schema["properties"]) == {"_YearMonth", "value with spaces"}

    result = model_type.model_validate(
        {
            "_private table": {
                "_YearMonth": "Month represented by the row.",
                "value with spaces": "Recorded value.",
            },
            "table_descriptions": {"_private table": "Private monthly values."},
            "database_description": "Example database.",
        }
    )
    columns = utils._model_value_by_alias(result, "_private table")
    assert utils._model_value_by_alias(columns, "_YearMonth") == "Month represented by the row."
    assert utils._model_value_by_alias(columns, "value with spaces") == "Recorded value."
    table_descriptions = result.table_descriptions
    assert utils._model_value_by_alias(table_descriptions, "_private table") == "Private monthly values."


def test_dynamic_description_schema_stays_cache_compatible_for_safe_names():
    tables = {"orders": {"fields": {"amount": {}}}}
    schema_engine = SimpleNamespace(mschema=SimpleNamespace(tables=tables))
    current = utils._create_database_description_model(
        schema_engine,
        missing_tables=["orders"],
        missing_fields=[("orders", "amount")],
        db_missing=True,
    )

    columns = create_model(
        "ordersColumnDescriptions",
        amount=(
            str,
            Field(description="Natural language description of the column 'amount' in table 'orders'"),
        ),
    )
    table_descriptions = create_model(
        "TableDescriptionsModel",
        orders=(str, Field(description="Natural language description of the table 'orders'")),
    )
    legacy = create_model(
        "DatabaseDescriptionModel",
        orders=(columns, Field(...)),
        table_descriptions=(table_descriptions, Field(...)),
        database_description=(str, Field(description="Natural language description of the whole database")),
    )

    assert current.model_json_schema() == legacy.model_json_schema()


def test_base_model_attribute_names_use_internal_aliases_without_warnings():
    tables = {"main": {"fields": {"json": {}, "model_dump": {}}}}
    schema_engine = SimpleNamespace(mschema=SimpleNamespace(tables=tables))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model_type = utils._create_database_description_model(
            schema_engine,
            missing_tables=[],
            missing_fields=[("main", "json"), ("main", "model_dump")],
            db_missing=False,
        )

    schema = model_type.model_json_schema()
    column_schema = next(
        definition
        for definition in schema["$defs"].values()
        if "json" in definition.get("properties", {})
    )
    assert set(column_schema["properties"]) == {"json", "model_dump"}

    result = model_type.model_validate(
        {"main": {"json": "JSON document.", "model_dump": "Stored model dump."}}
    )
    columns = utils._model_value_by_alias(result, "main")
    assert utils._model_value_by_alias(columns, "json") == "JSON document."
    assert utils._model_value_by_alias(columns, "model_dump") == "Stored model dump."


def test_dynamic_aliases_round_trip_through_unchanged_cache_serialization():
    tables = {"main.monthly": {"fields": {"_YearMonth": {}, "json": {}}}}
    schema_engine = SimpleNamespace(mschema=SimpleNamespace(tables=tables))
    output_type = utils._create_database_description_model(
        schema_engine,
        missing_tables=[],
        missing_fields=[("main.monthly", "_YearMonth"), ("main.monthly", "json")],
        db_missing=False,
    )
    result = output_type.model_validate(
        {"main.monthly": {"_YearMonth": "Reporting month.", "json": "JSON payload."}}
    )

    cached = runner._SerializedModel.wrap(result)
    assert isinstance(cached, runner._SerializedModel)
    assert runner._SerializedModel.unwrap(cached, output_type) == result
