"""Report discovery quality and usage per query and across the run.

Macro metrics average defined per-query scores; micro metrics pool TP/FP/FN.
Usage totals include failed queries, and averages use queries with usage.json.
Cached/cache-write tokens are part of input; reasoning tokens are part of output.
"""

import argparse
import json
from pathlib import Path

REFERENCE_KEYS = ("schema_capable_agents", "scope_relevant_agents", "row_relevant_agents")
STAGE1 = "stage_1_output_filtered_relevant_agents.json"
USAGE_FIELDS = (
    ("llm_calls", "LLM calls (runs)"),
    ("llm_requests", "LLM API requests"),
    ("llm_input_tokens", "LLM input tokens"),
    ("llm_cached_input_tokens", "LLM cached input tokens"),
    ("llm_cache_write_tokens", "LLM cache-write tokens"),
    ("llm_output_tokens", "LLM output tokens"),
    ("llm_reasoning_tokens", "LLM reasoning tokens"),
    ("llm_total_tokens", "LLM total tokens"),
    ("embedding_calls", "Embedding calls"),
    ("embedding_tokens", "Embedding tokens"),
    ("total_calls", "Total calls (API requests + embeddings)"),
    ("total_tokens", "Total tokens (LLM + embeddings)"),
    ("llm_duration_ms", "Duration (ms)"),
    ("llm_cost_usd", "LLM cost (USD)"),
    ("embedding_cost_usd", "Embedding cost (USD)"),
    ("cost_usd", "Total cost (USD)"),
    ("cost_uncached_usd", "Total cost without cache discount (USD)"),
)


def compute_metrics(relevant, selected):
    """Retain the original tuple interface for callers."""
    tp = len(set(relevant) & set(selected))
    fp = len(set(selected) - set(relevant))
    fn = len(set(relevant) - set(selected))
    precision, recall, f1 = micro_metrics(tp, fp, fn)
    return precision, recall, f1, tp, fp, fn


def micro_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return precision, recall, f1


def selection_metrics(relevant, selected):
    """Empty truth has undefined recall/F1 and an explicit abstention result."""
    relevant, selected = set(relevant), set(selected)
    tp, fp, fn = len(relevant & selected), len(selected - relevant), len(relevant - selected)
    return {
        "reference_count": len(relevant),
        "selected_count": len(selected),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / len(selected) if selected else (0.0 if relevant else None),
        "recall": tp / len(relevant) if relevant else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if relevant else None,
        "empty_reference": not relevant,
        "complete_reference": fn == 0 if relevant else None,
        "correct_abstention": not selected if not relevant else None,
        "missed": sorted(relevant - selected),
        "extra_selected": sorted(selected - relevant),
    }


def mean_defined(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def aggregate_reference(results, key):
    expected = [r for r in results if key in r.get("references", {})]
    scored = [r["metrics"][key] for r in expected if key in r.get("metrics", {})]
    nonempty_expected = sum(bool(r["references"][key]) for r in expected)
    nonempty_scored = [m for m in scored if not m["empty_reference"]]
    empty_scored = [m for m in scored if m["empty_reference"]]
    tp, fp, fn = (sum(m[k] for m in scored) for k in ("tp", "fp", "fn"))
    p, recall, f1 = micro_metrics(tp, fp, fn)
    completed = sum(m["complete_reference"] for m in nonempty_scored)
    return {
        "reference_key": key,
        "expected_queries": len(results),
        "queries_with_labels": len(expected),
        "successful_queries": len(scored),
        "failed_queries": len(results) - len(scored),
        "nonempty_expected": nonempty_expected,
        "nonempty_scored": len(nonempty_scored),
        "empty_expected": len(expected) - nonempty_expected,
        "empty_scored": len(empty_scored),
        "mean_reference_count_expected": mean_defined(len(r["references"][key]) for r in expected),
        "mean_selected_count_scored": mean_defined(m["selected_count"] for m in scored),
        "empty_reference_rate_expected": (len(expected) - nonempty_expected) / len(expected) if expected else None,
        "macro_precision": mean_defined(m["precision"] for m in scored),
        "macro_recall": mean_defined(m["recall"] for m in scored),
        "macro_f1": mean_defined(m["f1"] for m in scored),
        "micro_precision": p if scored else None,
        "micro_recall": recall if nonempty_scored else None,
        "micro_f1": f1 if nonempty_scored else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "complete_reference_rate_scored": completed / len(nonempty_scored) if nonempty_scored else None,
        "complete_reference_rate_all_expected": completed / nonempty_expected if nonempty_expected else None,
        "correct_abstention_rate": mean_defined(m["correct_abstention"] for m in empty_scored),
        "metrics_population": "successful cases; all-expected complete-reference rate includes failures",
    }


def read_references(input_data, reference_keys=REFERENCE_KEYS):
    names = [a["name"] for a in input_data["value"]["data_agents"]]
    if len(names) != len(set(names)):
        raise ValueError("Input contains duplicate agent names")
    refs = {}
    for key in reference_keys:
        value = input_data.get("extra", {}).get(key)
        if not isinstance(value, list) or any(not isinstance(a, str) for a in value):
            raise ValueError(f"Missing or invalid relevance label {key}")
        if len(value) != len(set(value)) or not set(value) <= set(names):
            raise ValueError(f"Duplicate or unknown agent in relevance label {key}")
        refs[key] = value
    return refs


def find_latest_json(query_log_dir, filename):
    direct = query_log_dir / filename
    candidates = [direct] if direct.exists() else sorted(query_log_dir.glob(f"*/{filename}"))
    return json.loads(candidates[-1].read_text()) if candidates else None


def find_input_file(query_log_dir, input_dir):
    if input_dir is not None:
        path = input_dir / f"{query_log_dir.name}.json"
        return path if path.is_file() else None
    direct = query_log_dir / f"{query_log_dir.name}.json"
    candidates = [direct] if direct.exists() else sorted(query_log_dir.glob(f"*/{query_log_dir.name}.json"))
    return candidates[-1] if candidates else None


def find_llm_stats(query_log_dir, usage=None):
    """Preserve the original usage fields, including its duration convention."""
    usage = find_latest_json(query_log_dir, "usage.json") if usage is None else usage
    if usage is None:
        return None
    llm, emb = usage.get("llm", {}), usage.get("embeddings", {})
    models = list(llm.get("per_model", {}).values())
    requests = llm.get("requests")
    if requests is None:
        if models and all("requests" in model for model in models):
            requests = sum(model["requests"] for model in models)
        elif not models and not llm.get("runs", 0):
            requests = 0
    inputs = sum(m.get("input_tokens", 0) for m in llm.get("per_model", {}).values())
    outputs = sum(m.get("output_tokens", 0) for m in llm.get("per_model", {}).values())
    return {
        "llm_calls": llm.get("runs", 0),
        "llm_requests": requests,
        "input_tokens": inputs,
        "cached_input_tokens": sum(m.get("cached_input_tokens", 0) for m in llm.get("per_model", {}).values()),
        "cache_write_tokens": sum(m.get("cache_write_tokens", 0) for m in llm.get("per_model", {}).values()),
        "output_tokens": outputs,
        "reasoning_tokens": sum(m.get("reasoning_tokens", 0) for m in llm.get("per_model", {}).values()),
        "total_tokens": inputs + outputs,
        "llm_duration_ms": round(usage.get("time_s", 0) * 1000),
        "embedding_calls": emb.get("calls", 0),
        "embedding_tokens": sum(m.get("input_tokens", 0) for m in emb.get("per_model", {}).values()),
        "embedding_duration_ms": 0,
        "ranking_duration_ms": 0,
        "llm_cost_usd": llm.get("cost"),
        "embedding_cost_usd": emb.get("cost"),
        "cost_usd": usage.get("total_cost"),
        "cost_uncached_usd": usage.get("total_cost_uncached"),
    }


def process_query(query_log_dir, input_dir=None, reference_keys=REFERENCE_KEYS):
    result = {"file": query_log_dir.name, "status": "error", "references": {}, "metrics": {}}
    # Usage is independent of whether input labels or stage-1 output can be scored.
    try:
        usage = find_latest_json(query_log_dir, "usage.json")
        if usage is not None:
            stats = find_llm_stats(query_log_dir, usage)
            for key in ("wall_time_s", "latency_s"):
                usage.pop(key, None)
            result.update(
                usage=usage,
                models=sorted(usage.get("llm", {}).get("per_model", {})),
                llm_calls=stats["llm_calls"],
                llm_requests=stats["llm_requests"],
                llm_input_tokens=stats["input_tokens"],
                llm_cached_input_tokens=stats["cached_input_tokens"],
                llm_cache_write_tokens=stats["cache_write_tokens"],
                llm_output_tokens=stats["output_tokens"],
                llm_reasoning_tokens=stats["reasoning_tokens"],
                llm_total_tokens=stats["total_tokens"],
                llm_duration_ms=stats["llm_duration_ms"],
                embedding_calls=stats["embedding_calls"],
                embedding_tokens=stats["embedding_tokens"],
                total_calls=stats["llm_requests"] + stats["embedding_calls"]
                if stats["llm_requests"] is not None
                else None,
                total_tokens=stats["total_tokens"] + stats["embedding_tokens"],
                llm_cost_usd=stats["llm_cost_usd"],
                embedding_cost_usd=stats["embedding_cost_usd"],
                cost_usd=stats["cost_usd"],
                cost_uncached_usd=stats["cost_uncached_usd"],
            )
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        result["usage_error"] = str(error)
    try:
        input_file = find_input_file(query_log_dir, input_dir)
        if input_file is None:
            raise ValueError("Current input file not found")
        input_data = json.loads(input_file.read_text())
        result["input_file"] = str(input_file.resolve())
        result["references"] = read_references(input_data, reference_keys)
        catalog = {a["name"]: a["path"] for a in input_data["value"]["data_agents"]}
        result["total_agents"] = len(catalog)
        stage1 = find_latest_json(query_log_dir, STAGE1)
        if stage1 is None:
            result.update(status="missing_output", error="Stage-1 output not found")
            return result
        if "data_agents" in stage1:
            actual = {a["name"]: a["path"] for a in stage1["data_agents"]}
            if actual != catalog:
                raise ValueError("Stage-1 agent catalog differs from current input")
        if "query" in stage1 and stage1["query"] != input_data["value"].get("query"):
            raise ValueError("Stage-1 query differs from current input")
        selected = [a["name"] for a in stage1["relevant_data_agents"]]
        if len(selected) != len(set(selected)) or not set(selected) <= catalog.keys():
            raise ValueError("Selected agents contain unknown or duplicate names")
        result.update(status="success", final_selected=selected)
        result["metrics"] = {k: selection_metrics(v, selected) for k, v in result["references"].items()}
    except (OSError, ValueError, TypeError, KeyError) as error:
        result.update(status="error", error=str(error), metrics={})
    return result


def aggregate_usage(results):
    measured = [r for r in results if "llm_total_tokens" in r]
    summary = {
        "queries_with_usage": len(measured),
        "queries_without_usage": len(results) - len(measured),
        "usage_population": "all queries with usage, including failures; averages per query with usage",
    }
    for key, _ in USAGE_FIELDS:
        values = [r[key] for r in measured]
        total = sum(values) if values and all(value is not None for value in values) else None
        summary[f"{key}_total"] = total
        summary[f"{key}_avg"] = total / len(measured) if total is not None else None
    return summary


def evaluate_logs(log_dir, input_dir=None, reference_keys=REFERENCE_KEYS):
    if input_dir is not None:
        if not input_dir.is_dir():
            raise ValueError(f"Input directory does not exist: {input_dir}")
        # Expected inputs provide the denominator, including absent query directories.
        dirs = [log_dir / p.stem for p in sorted(input_dir.glob("*.json"))]
    else:
        dirs = sorted(p for p in log_dir.iterdir() if p.is_dir())
    if not dirs:
        raise ValueError("No query inputs/directories found")
    results = [process_query(p, input_dir, reference_keys) for p in dirs]
    return {
        "log_dir": str(log_dir.resolve()),
        "input_dir": str(input_dir.resolve()) if input_dir else None,
        "total": len(results),
        "reference_keys": list(reference_keys),
        "reference_sets": {k: aggregate_reference(results, k) for k in reference_keys},
        **aggregate_usage(results),
        "results": results,
    }


def format_number(value, digits=4):
    return f"{value:.{digits}f}" if value is not None else "n/a"


def format_usage_value(key, value, average=False):
    if key.endswith("_usd"):
        return format_number(value, 6)
    return format_number(value, 2) if average else value


def format_table(headers, rows, right_align=()):
    rows = [[str(value) if value is not None else "n/a" for value in row] for row in rows]
    widths = [max([len(header), *(len(row[i]) for row in rows)]) for i, header in enumerate(headers)]

    def render(row):
        return " | ".join(
            value.rjust(widths[i]) if i in right_align else value.ljust(widths[i]) for i, value in enumerate(row)
        ).rstrip()

    return "\n".join([render(headers), "-+-".join("-" * width for width in widths), *(render(row) for row in rows)])


def format_report(summary):
    lines = [f"Discovery evaluation: {summary['total']} queries in {summary['log_dir']}", ""]
    for result in summary["results"]:
        lines.append(f"{result['file']} [{result['status']}]")
        if "error" in result:
            lines.append(f"  Error: {result['error']}")
        if "final_selected" in result:
            lines.append(f"  Selected: {result['final_selected']}")
        metric_rows, detail_rows = [], []
        for key in summary["reference_keys"]:
            metrics = result["metrics"].get(key)
            if metrics is None:
                metric_rows.append([key, *(["n/a"] * 6)])
                continue
            metric_rows.append(
                [
                    key,
                    *(format_number(metrics[name]) for name in ("precision", "recall", "f1")),
                    *(metrics[name] for name in ("tp", "fp", "fn")),
                ]
            )
            if metrics["missed"] or metrics["extra_selected"] or metrics["empty_reference"]:
                detail_rows.append([key, metrics["missed"], metrics["extra_selected"], metrics["correct_abstention"]])
        lines.extend(
            [
                "",
                format_table(
                    ["Relevance definition", "Precision", "Recall", "F1", "TP", "FP", "FN"],
                    metric_rows,
                    right_align=range(1, 7),
                ),
            ]
        )
        if detail_rows:
            lines.extend(
                [
                    "",
                    format_table(
                        ["Relevance definition", "Missed agents", "Extra agents", "Correct abstention"], detail_rows
                    ),
                ]
            )
        lines.extend(
            [
                "",
                "Usage",
                format_table(
                    ["Measurement", "Value"],
                    [[label, format_usage_value(key, result.get(key))] for key, label in USAGE_FIELDS],
                    right_align=(1,),
                ),
            ]
        )
        if "llm_total_tokens" not in result:
            lines.append(f"  Usage: n/a ({result.get('usage_error', 'usage.json not found')})")
        lines.append("")

    lines.append("Aggregate precision / recall / F1 (P = precision, R = recall)")
    aggregate_rows = []
    for key, values in summary["reference_sets"].items():
        aggregate_rows.append(
            [
                key,
                f"{values['successful_queries']}/{values['expected_queries']}",
                *(
                    format_number(values[f"{average}_{metric}"])
                    for average in ("macro", "micro")
                    for metric in ("precision", "recall", "f1")
                ),
            ]
        )
    lines.extend(
        [
            format_table(
                [
                    "Relevance definition",
                    "Scored/total",
                    "Macro P",
                    "Macro R",
                    "Macro F1",
                    "Micro P",
                    "Micro R",
                    "Micro F1",
                ],
                aggregate_rows,
                right_align=range(1, 8),
            ),
            "Metrics use successful queries; undefined scores appear as n/a.",
        ]
    )
    lines.extend(
        [
            "",
            f"Usage totals and averages: {summary['queries_with_usage']}/{summary['total']} queries with usage",
            format_table(
                ["Measurement", "Total", "Avg/query"],
                [
                    [
                        label,
                        format_usage_value(key, summary[f"{key}_total"]),
                        format_usage_value(key, summary[f"{key}_avg"], average=True),
                    ]
                    for key, label in USAGE_FIELDS
                ],
                right_align=(1, 2),
            ),
            "Includes failed queries; averages use queries with usage, excluding missing usage.",
            "n/a indicates missing measurements; API requests are counted separately from LLM runs.",
            "Cached/cache-write tokens are included in input; reasoning tokens are included in output.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log_dir", "--log-dir", type=Path, required=True)
    parser.add_argument("--input_dir", "--input-dir", type=Path)
    parser.add_argument("--output_dir", "--output-dir", type=Path)
    parser.add_argument(
        "--reference-keys", nargs="+", default=list(REFERENCE_KEYS), choices=[*REFERENCE_KEYS, "relevant_data_agents"]
    )
    args = parser.parse_args()
    if not args.log_dir.is_dir():
        parser.error(f"Log directory does not exist: {args.log_dir}")
    try:
        summary = evaluate_logs(args.log_dir, args.input_dir, args.reference_keys)
    except ValueError as error:
        parser.error(str(error))
    output = args.output_dir or args.log_dir
    output.mkdir(parents=True, exist_ok=True)
    path = output / "eval_relevance_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    report = format_report(summary)
    print(report, end="")
    if args.output_dir is not None:
        report_path = output / f"{args.log_dir.name}.log"
        report_path.write_text(report, encoding="utf-8")
        print(f"Report written to {report_path}")
    print(f"Results written to {path}")


if __name__ == "__main__":
    main()
