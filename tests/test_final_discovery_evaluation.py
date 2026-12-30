"""Current labels, missing cases and empty reference sets remain explicit."""

import json

import pytest

from scripts import evaluate_discovery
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


@pytest.fixture
def evaluation_run(tmp_path):
    inputs, logs = tmp_path / "inputs", tmp_path / "logs"
    inputs.mkdir()
    logs.mkdir()
    catalog = [{"name": f"A{i}", "path": f"{i}.db"} for i in range(1, 5)]
    cases = [
        ("a", [["A1", "A2", "A3"], ["A1", "A2"], ["A1"]], ["A1"]),
        ("b", [["A1"], ["A1", "A4"], ["A4"]], ["A1", "A2", "A3"]),
        ("missing", [["A1"]] * 3, None),
    ]
    for slug, labels, selected in cases:
        (inputs / f"{slug}.json").write_text(
            json.dumps({"value": {"data_agents": catalog}, "extra": dict(zip(REFERENCE_KEYS, labels, strict=True))})
        )
        if selected is not None:
            query = logs / slug
            query.mkdir()
            (query / STAGE1).write_text(
                json.dumps({"relevant_data_agents": [a for a in catalog if a["name"] in selected]})
            )
    (logs / "a" / "usage.json").write_text(
        json.dumps(
            {
                "time_s": 2,
                "total_cost": 0.00123,
                "total_cost_uncached": 0.00243,
                "llm": {
                    "runs": 2,
                    "requests": 3,
                    "cost": 0.0012,
                    "per_model": {
                        "model1": {
                            "input_tokens": 100,
                            "cached_input_tokens": 40,
                            "cache_write_tokens": 10,
                            "output_tokens": 15,
                            "reasoning_tokens": 5,
                        },
                        "model2": {"input_tokens": 20, "output_tokens": 5},
                    },
                },
                "embeddings": {"calls": 4, "cost": 0.00003, "per_model": {"emb": {"input_tokens": 30}}},
            }
        )
    )
    (logs / "b" / "usage.json").write_text(
        json.dumps(
            {
                "time_s": 4,
                "total_cost": 0.00231,
                "total_cost_uncached": 0.00301,
                "llm": {
                    "runs": 1,
                    "requests": 5,
                    "cost": 0.0023,
                    "per_model": {
                        "model1": {
                            "input_tokens": 80,
                            "cached_input_tokens": 20,
                            "cache_write_tokens": 5,
                            "output_tokens": 30,
                            "reasoning_tokens": 10,
                        }
                    },
                },
                "embeddings": {"calls": 2, "cost": 0.00001, "per_model": {"emb": {"input_tokens": 10}}},
            }
        )
    )
    return inputs, logs


def test_all_reference_sets_have_distinct_macro_and_micro_scores(evaluation_run):
    inputs, logs = evaluation_run
    summary = evaluate_logs(logs, inputs)
    expected = [
        (2 / 3, 2 / 3, 0.5, 0.5, 0.5, 0.5),
        (2 / 3, 0.5, 8 / 15, 0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5, 0.25, 0.5, 1 / 3),
    ]
    fields = [f"{average}_{metric}" for average in ("macro", "micro") for metric in ("precision", "recall", "f1")]
    for key, scores in zip(REFERENCE_KEYS, expected, strict=True):
        values = summary["reference_sets"][key]
        assert [values[field] for field in fields] == pytest.approx(scores)
        assert values["successful_queries"] == 2
        assert values["failed_queries"] == 1


def test_all_usage_totals_and_averages_do_not_double_count_token_details(evaluation_run):
    inputs, logs = evaluation_run
    summary = evaluate_logs(logs, inputs)
    assert summary["queries_with_usage"] == 2
    assert summary["queries_without_usage"] == 1
    expected = {
        "llm_calls": 3,
        "llm_requests": 8,
        "llm_input_tokens": 200,
        "llm_cached_input_tokens": 60,
        "llm_cache_write_tokens": 15,
        "llm_output_tokens": 50,
        "llm_reasoning_tokens": 15,
        "llm_total_tokens": 250,
        "embedding_calls": 6,
        "embedding_tokens": 40,
        "total_calls": 14,
        "total_tokens": 290,
        "llm_duration_ms": 6000,
    }
    for key, total in expected.items():
        assert summary[f"{key}_total"] == total
        assert summary[f"{key}_avg"] == total / 2
    a, b, missing = summary["results"]
    assert a["llm_input_tokens"] == 120
    assert a["total_tokens"] == 170
    assert b["total_tokens"] == 120
    assert missing["status"] == "missing_output"
    assert "llm_calls" not in missing


def test_costs_are_reported_per_query_and_aggregated_in_usd(evaluation_run):
    inputs, logs = evaluation_run
    summary = evaluate_logs(logs, inputs)
    expected = {
        "llm_cost_usd": 0.0035,
        "embedding_cost_usd": 0.00004,
        "cost_usd": 0.00354,
        "cost_uncached_usd": 0.00544,
    }
    for key, total in expected.items():
        assert summary[f"{key}_total"] == pytest.approx(total)
        assert summary[f"{key}_avg"] == pytest.approx(total / 2)
    a, b, missing = summary["results"]
    assert a["cost_usd"] == 0.00123
    assert b["cost_usd"] == 0.00231
    assert missing.get("cost_usd") is None


@pytest.mark.parametrize("cost", [None, 0.0])
def test_missing_costs_are_distinct_from_zero_costs(evaluation_run, cost):
    inputs, logs = evaluation_run
    for slug in ("a", "b"):
        path = logs / slug / "usage.json"
        usage = json.loads(path.read_text())
        if cost is None:
            usage.pop("total_cost")
        else:
            usage["total_cost"] = cost
        path.write_text(json.dumps(usage))
    summary = evaluate_logs(logs, inputs)
    assert summary["cost_usd_total"] == cost
    assert summary["cost_usd_avg"] == cost
    assert summary["results"][0]["cost_usd"] == cost
    assert summary["llm_input_tokens_total"] == 200


@pytest.mark.parametrize("per_model_requests", [True, False])
def test_api_request_counts_use_models_and_keep_unknown_counts_explicit(evaluation_run, per_model_requests):
    inputs, logs = evaluation_run
    path = logs / "a" / "usage.json"
    usage = json.loads(path.read_text())
    usage["llm"].pop("requests")
    if per_model_requests:
        usage["llm"]["per_model"]["model1"]["requests"] = 2
        usage["llm"]["per_model"]["model2"]["requests"] = 1
    path.write_text(json.dumps(usage))
    summary = evaluate_logs(logs, inputs)
    assert summary["llm_requests_total"] == (8 if per_model_requests else None)
    assert summary["total_calls_total"] == (14 if per_model_requests else None)
    assert summary["llm_calls_total"] == 3
    assert summary["total_tokens_total"] == 290


@pytest.mark.parametrize("failure", ["missing_output", "invalid_labels", "invalid_output", "missing_input"])
def test_failed_queries_keep_usage_in_totals(evaluation_run, failure):
    inputs, logs = evaluation_run
    query = logs / "a"
    if failure == "missing_output":
        (query / STAGE1).unlink()
    elif failure == "invalid_output":
        (query / STAGE1).write_text("invalid json")
    elif failure == "missing_input":
        (inputs / "a.json").unlink()
    else:
        path = inputs / "a.json"
        data = json.loads(path.read_text())
        data["extra"].pop(REFERENCE_KEYS[0])
        path.write_text(json.dumps(data))
    summary = evaluate_logs(logs, inputs if failure != "missing_input" else None)
    result = summary["results"][0]
    assert result["status"] != "success"
    assert result["metrics"] == {}
    assert result["llm_input_tokens"] == 120
    assert summary["llm_input_tokens_total"] == 200
    assert summary["llm_input_tokens_avg"] == 100
    assert result["cost_usd"] == 0.00123
    assert summary["cost_usd_total"] == pytest.approx(0.00354)
    assert summary["cost_usd_avg"] == pytest.approx(0.00177)


@pytest.mark.parametrize("contents", [None, "invalid json", "[]"])
def test_missing_or_invalid_usage_does_not_prevent_scoring(evaluation_run, contents):
    inputs, logs = evaluation_run
    for slug in ("a", "b"):
        path = logs / slug / "usage.json"
        if contents is None:
            path.unlink()
        else:
            path.write_text(contents)
    summary = evaluate_logs(logs, inputs)
    assert summary["queries_with_usage"] == 0
    assert summary["llm_input_tokens_total"] is None
    assert summary["llm_input_tokens_avg"] is None
    assert summary["cost_usd_total"] is None
    assert summary["cost_usd_avg"] is None
    assert summary["reference_sets"][REFERENCE_KEYS[0]]["successful_queries"] == 2
    assert "Usage: n/a" in evaluate_discovery.format_report(summary)


def test_cli_prints_and_saves_full_metrics_and_usage(evaluation_run, tmp_path, monkeypatch, capsys):
    inputs, logs = evaluation_run
    output = tmp_path / "report"
    monkeypatch.setattr(
        "sys.argv",
        ["evaluate_discovery", "--log-dir", str(logs), "--input-dir", str(inputs), "--output-dir", str(output)],
    )
    evaluate_discovery.main()
    stdout = capsys.readouterr().out
    rows = [tuple(cell.strip() for cell in line.split(" | ")) for line in stdout.splitlines() if " | " in line]
    assert ("Relevance definition", "Precision", "Recall", "F1", "TP", "FP", "FN") in rows
    assert ("Measurement", "Total", "Avg/query") in rows
    for key in REFERENCE_KEYS:
        assert sum(row[0] == key and len(row) == 7 for row in rows) == 3
        assert (key, *("n/a" for _ in range(6))) in rows
    assert ("schema_capable_agents", "1.0000", "0.3333", "0.5000", "1", "0", "2") in rows
    assert ("schema_capable_agents", "2/3", "0.6667", "0.6667", "0.5000", "0.5000", "0.5000", "0.5000") in rows
    assert ("scope_relevant_agents", "2/3", "0.6667", "0.5000", "0.5333", "0.5000", "0.5000", "0.5000") in rows
    assert ("row_relevant_agents", "2/3", "0.5000", "0.5000", "0.5000", "0.2500", "0.5000", "0.3333") in rows
    assert ("LLM input tokens", "120") in rows
    assert ("LLM input tokens", "200", "100.00") in rows
    assert ("Total tokens (LLM + embeddings)", "290", "145.00") in rows
    assert ("LLM cost (USD)", "0.001200") in rows
    assert ("Embedding cost (USD)", "0.000030") in rows
    assert ("Total cost (USD)", "0.001230") in rows
    assert ("Total cost (USD)", "0.003540", "0.001770") in rows
    assert ("Total cost without cache discount (USD)", "0.005440", "0.002720") in rows
    assert "missing [missing_output]" in stdout
    summary = json.loads((output / "eval_relevance_summary.json").read_text())
    assert summary["llm_calls_total"] == 3
    assert summary["cost_usd_total"] == pytest.approx(0.00354)
    assert (output / "logs.log").read_text() == evaluate_discovery.format_report(summary)
