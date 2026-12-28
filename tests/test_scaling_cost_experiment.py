"""Sampling and analysis reuse the ordinary discovery-stage file format."""

import csv
import json

import pytest

from qcp_adaptive_termination.pipeline import load_input
from scripts import scaling_cost_experiment as scaling
from scripts.evaluate_discovery import STAGE1


def inputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    agents = [{"type": "sql", "name": f"A{i}", "path": f"dataset-50/{i}.db"} for i in range(1, 501)]
    extra = {
        "schema_capable_agents": [a["name"] for a in agents],
        "scope_relevant_agents": [a["name"] for a in agents[:250]],
        "row_relevant_agents": [a["name"] for a in agents[:100]],
        "relevant_data_agents": [a["name"] for a in agents[:250]],
        "full_answer": ["original answer"],
    }
    for name in ("query1", "query2"):
        (source / f"{name}.json").write_text(
            json.dumps(
                {
                    "value": {"__type__": "CollaborativeQueryAnswering", "query": name, "data_agents": agents},
                    "extra": extra,
                }
            )
        )
    return source


def test_nested_sampling_is_a_normal_pipeline_input_and_preserves_source(tmp_path):
    source = inputs(tmp_path)
    before = {p.name: p.read_bytes() for p in source.glob("*.json")}
    output = tmp_path / "sampled"
    scaling.prepare(source, output, [5, 10], seed=42)
    pools = []
    for n in (5, 10):
        path = output / f"n_{n:03d}/_meta/input/query1.json"
        data, extra = load_input(path)
        assert len(data.data_agents) == n
        names = {a.name for a in data.data_agents}
        assert set(extra["row_relevant_agents"]) <= names
        assert set(extra["scope_relevant_agents"]) <= names
        assert extra["full_answer"] == ["original answer"]
        other, _ = load_input(path.with_name("query2.json"))
        assert data.data_agents == other.data_agents
        pools.append([a.name for a in data.data_agents])
    assert pools[1][:5] == pools[0]
    assert {p.name: p.read_bytes() for p in source.glob("*.json")} == before


def test_dry_run_has_no_writes(tmp_path, capsys):
    source = inputs(tmp_path)
    output = tmp_path / "sampled"
    scaling.prepare(source, output, [5, 10], dry_run=True)
    assert json.loads(capsys.readouterr().out)["discovery_runs"] == 4
    assert not output.exists()


def test_analysis_reads_standard_stage_outputs_and_keeps_failed_usage(tmp_path):
    source = inputs(tmp_path)
    prepared, logs = tmp_path / "sampled", tmp_path / "logs"
    scaling.prepare(source, prepared, [5])
    for name in ("query1", "query2"):
        directory = logs / "n_005" / name
        directory.mkdir(parents=True)
        usage = {
            "time_s": 2,
            "total_cost": 0.01,
            "llm": {"runs": 1, "per_model": {"test/model": {"input_tokens": 10, "output_tokens": 2}}},
        }
        (directory / "usage.json").write_text(json.dumps(usage))
        if name == "query1":
            data = json.loads((prepared / "n_005/_meta/input/query1.json").read_text())["value"]
            (directory / STAGE1).write_text(
                json.dumps({"query": data["query"], "data_agents": data["data_agents"], "relevant_data_agents": []})
            )
    result = scaling.analyze(prepared, logs)
    assert result[0]["expected_queries"] == 2 and result[0]["successful_queries"] == 1
    assert "mean_latency_s" not in result[0]
    assert result[0]["mean_llm_calls"] == 1
    with (logs / "scaling_per_query.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[1]["status"] == "missing_output"
    assert "latency_s" not in rows[1]
    assert rows[1]["input_tokens"] == "10"
    assert (logs / "scaling_aggregate.csv").exists()
    assert not list(logs.rglob("*.png"))


@pytest.mark.parametrize("sizes", [[0], [501]])
def test_invalid_pool_sizes(tmp_path, sizes):
    with pytest.raises(ValueError, match="Pool sizes"):
        scaling.prepare(inputs(tmp_path), tmp_path / "output", sizes)
