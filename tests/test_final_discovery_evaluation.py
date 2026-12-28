"""Current labels, missing cases and empty reference sets remain explicit."""

import json

from scripts.evaluate_discovery import REFERENCE_KEYS, STAGE1, aggregate_reference, evaluate_logs, selection_metrics


def test_empty_reference_has_undefined_recall_and_explicit_abstention():
    abstain = selection_metrics([], [])
    assert abstain["recall"] is None and abstain["f1"] is None
    assert abstain["correct_abstention"] is True
    predicted = selection_metrics([], ["A1"])
    assert predicted["fp"] == 1 and predicted["precision"] == 0
    assert predicted["correct_abstention"] is False


def test_current_labels_override_copies_and_missing_outputs_count(tmp_path):
    inputs, logs = tmp_path / "input", tmp_path / "logs"
    inputs.mkdir()
    logs.mkdir()
    catalog = [{"name": "A1", "path": "1.db"}, {"name": "A2", "path": "2.db"}]
    source = {
        "value": {"data_agents": catalog},
        "extra": {
            "schema_capable_agents": ["A1", "A2"],
            "scope_relevant_agents": ["A1"],
            "row_relevant_agents": [],
            "relevant_data_agents": ["A2"],
        },
    }
    for slug in ("exists", "missing"):
        (inputs / f"{slug}.json").write_text(json.dumps(source))
    query = logs / "exists"
    query.mkdir()
    (query / STAGE1).write_text(json.dumps({"data_agents": catalog, "relevant_data_agents": [catalog[0]]}))
    (query / "exists.json").write_text(json.dumps({"extra": {"relevant_data_agents": ["A2"]}}))
    result = evaluate_logs(logs, inputs)
    assert result["total"] == 2
    assert result["results"][1]["status"] == "missing_output"
    assert result["reference_sets"]["scope_relevant_agents"]["complete_reference_rate_all_expected"] == 0.5
    row = result["reference_sets"]["row_relevant_agents"]
    assert row["empty_expected"] == 2 and row["empty_scored"] == 1
    assert row["macro_recall"] is None
    assert row["fp"] == 1


def test_full_precision_and_empty_false_positives_in_micro():
    records = []
    for truth, predicted in [(["A1"], ["A1", "A2", "A3"]), ([], ["A1"])]:
        records.append(
            {
                "references": {REFERENCE_KEYS[0]: truth},
                "metrics": {REFERENCE_KEYS[0]: selection_metrics(truth, predicted)},
            }
        )
    summary = aggregate_reference(records, REFERENCE_KEYS[0])
    assert summary["macro_precision"] == 1 / 6
    assert summary["micro_precision"] == 1 / 4
    assert summary["macro_recall"] == 1


def test_original_timing_is_preserved_and_added_fields_are_excluded(tmp_path):
    inputs, logs = tmp_path / "inputs", tmp_path / "logs"
    inputs.mkdir()
    query = logs / "query"
    query.mkdir(parents=True)
    catalog = [{"name": "A1", "path": "1.db"}]
    (inputs / "query.json").write_text(
        json.dumps({"value": {"data_agents": catalog}, "extra": {key: ["A1"] for key in REFERENCE_KEYS}})
    )
    (query / STAGE1).write_text(json.dumps({"data_agents": catalog, "relevant_data_agents": catalog}))
    original_usage = {
        "time_s": 123,
        "latency_s": 456,
        "wall_time_s": 456,
        "llm_duration_ms": 789,
        "llm": {"runs": 2, "per_model": {"test/model": {"input_tokens": 10}}},
    }
    usage_file = query / "usage.json"
    usage_file.write_text(json.dumps(original_usage))
    result = evaluate_logs(logs, inputs)["results"][0]
    assert "wall_time_s" not in result
    assert result["usage"]["time_s"] == 123
    assert result["usage"]["llm_duration_ms"] == 789
    assert result["llm_duration_ms"] == 123000
    assert not any(key in result["usage"] for key in ("latency_s", "wall_time_s"))
    assert result["usage"]["llm"]["runs"] == 2
    assert json.loads(usage_file.read_text()) == original_usage


def test_usage_report_keeps_original_elapsed_time_and_tokens(monkeypatch):
    from agents.usage import Usage

    from qcp_adaptive_termination.models import Config
    from scripts.usage import UsageReport

    monkeypatch.setattr("scripts.usage.time.monotonic", lambda: 12.5)
    report = UsageReport(started_at=10.0)
    report.record_llm("role", None, None, "test/model", Usage(requests=1, input_tokens=10, output_tokens=2))
    config = Config(models={"costs": {"test/model": {"input": 1, "output": 2}}})
    summary = report.summarize(config)
    assert summary["time_s"] == 2.5
    assert summary["llm"]["runs"] == 1
    assert summary["llm"]["per_model"]["test/model"]["input_tokens"] == 10
    assert summary["total_cost"] == 14 / 1_000_000
