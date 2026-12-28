"""Prepare nested Wikidata-500 inputs and summarize ordinary discovery run logs."""

import argparse
import csv
import json
import random
import re
from copy import deepcopy
from pathlib import Path

from scripts.evaluate_discovery import REFERENCE_KEYS, evaluate_logs, mean_defined

POOL_SIZES = [5, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500]
LABEL_KEYS = (*REFERENCE_KEYS, "relevant_data_agents")


def prepare(input_dir, output_dir, sizes=POOL_SIZES, seed=42, dry_run=False):
    files = sorted(input_dir.glob("*.json"))
    if not files:
        raise ValueError(f"No query inputs in {input_dir}")
    documents = [json.loads(path.read_text()) for path in files]
    catalog = {a["name"]: a for a in documents[0]["value"]["data_agents"]}
    if len(catalog) != 500 or any(
        len(doc["value"]["data_agents"]) != 500 or {a["name"]: a for a in doc["value"]["data_agents"]} != catalog
        for doc in documents
    ):
        raise ValueError("Inputs must share the same 500-agent catalog")
    sizes = sorted(set(sizes))
    if not sizes or any(n < 1 or n > 500 for n in sizes):
        raise ValueError("Pool sizes must be in [1, 500]")
    names = sorted(catalog, key=lambda name: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)])
    random.Random(seed).shuffle(names)
    info = {
        "seed": seed,
        "pool_sizes": sizes,
        "queries": len(files),
        "discovery_runs": len(files) * len(sizes),
        "source_input_dir": str(input_dir.resolve()),
        "agent_order": names,
    }
    if dry_run:
        print(json.dumps({k: v for k, v in info.items() if k != "agent_order"}, indent=2))
        return info
    output_dir.mkdir(parents=True, exist_ok=True)
    for n in sizes:
        directory = output_dir / f"n_{n:03d}" / "_meta/input"
        directory.mkdir(parents=True, exist_ok=True)
        selected = set(names[:n])
        for path, original in zip(files, documents, strict=True):
            data = deepcopy(original)
            data["value"]["data_agents"] = [deepcopy(catalog[name]) for name in names[:n]]
            for key in LABEL_KEYS:
                if key in data.get("extra", {}):
                    data["extra"][key] = [name for name in data["extra"][key] if name in selected]
            (directory / path.name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    (output_dir / "sampling.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def usage_numbers(result):
    usage = result.get("usage", {})
    llm = usage.get("llm", {})
    models = llm.get("per_model", {})
    return {
        "llm_calls": llm.get("runs"),
        "input_tokens": sum(m.get("input_tokens", 0) for m in models.values()) if usage else None,
        "output_tokens": sum(m.get("output_tokens", 0) for m in models.values()) if usage else None,
        "embedding_tokens": sum(
            m.get("input_tokens", 0) for m in usage.get("embeddings", {}).get("per_model", {}).values()
        )
        if usage
        else None,
        "cost_usd": usage.get("total_cost"),
        "cost_uncached_usd": usage.get("total_cost_uncached"),
        "models": "|".join(sorted(models)),
    }


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze(input_dir, log_dir):
    sampling = json.loads((input_dir / "sampling.json").read_text())
    pools, query_rows, aggregate_rows = [], [], []
    for n in sampling["pool_sizes"]:
        summary = evaluate_logs(log_dir / f"n_{n:03d}", input_dir / f"n_{n:03d}" / "_meta/input")
        records = summary["results"]
        success = [r for r in records if r["status"] == "success"]
        values = [usage_numbers(r) for r in success]
        means = {
            f"mean_{key}": mean_defined(v[key] for v in values)
            for key in (
                "llm_calls",
                "input_tokens",
                "output_tokens",
                "embedding_tokens",
                "cost_usd",
                "cost_uncached_usd",
            )
        }
        pool = {
            "pool_size": n,
            "expected_queries": summary["total"],
            "successful_queries": len(success),
            "reference_sets": summary["reference_sets"],
            **means,
        }
        pools.append(pool)
        for metrics in summary["reference_sets"].values():
            aggregate_rows.append({"pool_size": n, **metrics, **means})
        for record in records:
            row = {
                "pool_size": n,
                "query_file": record["file"],
                "status": record["status"],
                "selected_count": len(record.get("final_selected", [])) if record["status"] == "success" else None,
                **usage_numbers(record),
            }
            for key in REFERENCE_KEYS:
                prefix = key.removesuffix("_agents")
                row[f"{prefix}_reference_count"] = (
                    len(record["references"][key]) if key in record["references"] else None
                )
                for metric in ("precision", "recall", "f1", "tp", "fp", "fn", "correct_abstention"):
                    row[f"{prefix}_{metric}"] = record.get("metrics", {}).get(key, {}).get(metric)
            query_rows.append(row)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "scaling_summary.json").write_text(json.dumps({"sampling": sampling, "pools": pools}, indent=2) + "\n")
    write_csv(log_dir / "scaling_per_query.csv", query_rows)
    write_csv(log_dir / "scaling_aggregate.csv", aggregate_rows)
    return pools


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Create normal pipeline inputs from the 500-agent dataset")
    prep.add_argument("--input-dir", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--pool-sizes", nargs="+", type=int, default=POOL_SIZES)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--dry-run", action="store_true")
    report = commands.add_parser("analyze", help="Read stage-1 outputs and usage.json in the existing run format")
    report.add_argument("--input-dir", type=Path, required=True, help="Prepared sampling input root")
    report.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.input_dir, args.output_dir, args.pool_sizes, args.seed, args.dry_run)
    else:
        analyze(args.input_dir, args.log_dir)


if __name__ == "__main__":
    main()
