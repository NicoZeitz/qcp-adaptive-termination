"""Description variants stay isolated across registry, disk, and in-flight caches."""

import asyncio
import sqlite3
from unittest.mock import AsyncMock

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from qcp_adaptive_termination import agent_registry, embedding
from qcp_adaptive_termination.agent_registry import utils
from qcp_adaptive_termination.models import Config, DataAgent
from qcp_adaptive_termination.observability import context
from qcp_adaptive_termination.observability.cache import Cache
from scripts.create_unscoped_comments import create_sidecars


def _database(folder, scope="Canada", unscoped=True):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "countries.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE countries (id INTEGER PRIMARY KEY, name TEXT)")
    comments = {
        "__database__": f"Geographic database covering {scope}, including countries.",
        "countries": {
            "__table__": f"Sovereign countries in {scope}.",
            "id": "Identifier for the country.",
            "name": "Name of the country.",
        },
    }
    path.with_suffix(".comments.yaml").write_text(yaml.safe_dump(comments))
    if unscoped:
        create_sidecars(folder)
    return DataAgent(name="A1", path="countries.db")


def test_config_defaults_and_validation():
    assert Config().schema_description_mode == "scoped"
    with pytest.raises(ValidationError):
        Config(schema_description_mode="unknown")


def test_registry_switches_modes_and_data_roots_in_one_process(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    agent = _database(first)
    _database(second, scope="Germany")
    llm = AsyncMock(side_effect=AssertionError("Complete descriptions must not call the LLM"))
    monkeypatch.setattr(utils, "_describe_schema_via_llm", llm)

    async def run():
        utils._load_registry_data.cache_clear()
        try:
            with context.data_context(first):
                with context.config_context(Config()):
                    scoped = await agent_registry.load(agent)
                with context.config_context(Config(schema_description_mode="unscoped")):
                    neutral = await agent_registry.load(agent)
                    assert await agent_registry.load(agent) is neutral
                    assert await agent_registry.technical_description(agent) == neutral.technical_description
                with context.config_context(Config()):
                    assert await agent_registry.load(agent) is scoped
            with context.data_context(second), context.config_context(Config()):
                other = await agent_registry.load(agent)
            assert "Canada" in scoped.natural_language_description
            assert "Germany" in other.natural_language_description
            assert "Canada" not in neutral.natural_language_description
            assert "Canada" not in neutral.technical_description
            table = next(iter(neutral.individual_descriptions.values()))
            assert table.natural_language_description == "Sovereign countries."
            assert table.columns["name"].natural_language_description == "Name of the country."
            assert "Canada" not in table.technical_description
        finally:
            utils._load_registry_data.cache_clear()

    asyncio.run(run())
    llm.assert_not_called()


@pytest.mark.parametrize("problem", ["missing", "malformed", "incomplete"])
def test_unscoped_sidecars_never_fall_back(tmp_path, monkeypatch, problem):
    agent = _database(tmp_path, unscoped=False)
    sidecar = tmp_path / "countries.comments.unscoped.yaml"
    if problem == "malformed":
        sidecar.write_text("[invalid yaml")
    elif problem == "incomplete":
        sidecar.write_text("__database__: Countries.\n")
    llm = AsyncMock(side_effect=AssertionError("No unscoped LLM fallback"))
    monkeypatch.setattr(utils, "_describe_schema_via_llm", llm)

    async def run():
        utils._load_registry_data.cache_clear()
        try:
            with context.data_context(tmp_path):
                with context.config_context(Config()):
                    assert "Canada" in (await agent_registry.load(agent)).natural_language_description
                with (
                    context.config_context(Config(schema_description_mode="unscoped")),
                    pytest.raises(FileNotFoundError if problem == "missing" else ValueError, match="unscoped"),
                ):
                    await agent_registry.load(agent)
        finally:
            utils._load_registry_data.cache_clear()

    asyncio.run(run())
    llm.assert_not_called()


def test_disk_cache_isolates_all_stages_and_retains_scoped_keys(tmp_path):
    cache = Cache(tmp_path)
    with context.config_context(Config()):
        scoped_path = cache.cache_file_for_key("same prompt")
        cache.store("same prompt", "scoped result")
    with context.config_context(Config(schema_description_mode="unscoped")):
        assert cache.cache_file_for_key("same prompt") != scoped_path
        assert cache.get("same prompt") == (None, False)
        cache.store("same prompt", "unscoped result")
    with context.config_context(Config()):
        assert cache.get("same prompt") == ("scoped result", True)


def test_embedding_disk_and_inflight_caches_isolate_mode_and_model(tmp_path, monkeypatch):
    configs = [
        Config(),
        Config(schema_description_mode="unscoped"),
        Config(models={"embedding": "another/model"}),
    ]
    calls = []

    async def create_batch(texts):
        cfg = context.get_config()
        identity = (cfg.schema_description_mode, cfg.models.embedding)
        calls.append(identity)
        await asyncio.sleep(0)
        return [np.array([configs.index(cfg)], dtype=np.float32) for _ in texts]

    monkeypatch.setattr(embedding, "_create_batched", create_batch)
    monkeypatch.setattr(embedding, "_num_tokens_from_string", lambda texts: [1] * len(texts))
    monkeypatch.setattr(embedding.hooks, "fire_post", AsyncMock())

    async def request(cfg):
        with context.config_context(cfg):
            return await embedding.create(["same text", "same text"])

    async def run():
        with context.cache_context(tmp_path):
            first = await asyncio.gather(*(request(cfg) for cfg in configs))
            repeated = await asyncio.gather(*(request(cfg) for cfg in configs))
        for i, (initial, cached) in enumerate(zip(first, repeated, strict=True)):
            for value in [*initial, *cached]:
                np.testing.assert_array_equal(value, [i])
        assert len(calls) == 3
        assert not embedding._inflight

    asyncio.run(run())


def test_sidecar_generation_preserves_schema_keys_and_column_text(tmp_path):
    _database(tmp_path, scope="NATO countries", unscoped=False)
    source = yaml.safe_load((tmp_path / "countries.comments.yaml").read_text())
    targets = create_sidecars(tmp_path)
    assert len(targets) == 1
    result = yaml.safe_load(targets[0].read_text())
    assert result.keys() == source.keys()
    assert result["countries"].keys() == source["countries"].keys()
    for name in ["id", "name"]:
        assert result["countries"][name] == source["countries"][name]
    assert "NATO" not in targets[0].read_text()
    assert create_sidecars(tmp_path) == targets
