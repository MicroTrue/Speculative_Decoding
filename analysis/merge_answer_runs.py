"""Validate and merge independent complete-answer validation shards."""

import argparse
import json
from pathlib import Path

from analysis.answer_mismatch import summarize


COMPATIBILITY_FIELDS = (
    "source_sha256", "dataset", "windows", "dtype", "models", "versions",
    "python_version", "attention_backend", "float32_matmul_precision",
    "cuda_matmul_allow_tf32", "policy", "controls", "split",
)


def merge_runs(run_dirs, output_dir, expected_families=20):
    reports, rows = [], []
    seeds, sample_ids = set(), set()
    for directory in run_dirs:
        report = json.loads((directory / "summary.json").read_text())
        if reports and any(report[field] != reports[0][field] for field in COMPATIBILITY_FIELDS):
            raise ValueError("Shard provenance differs; refusing to merge")
        selected = set(report["selected_seeds"])
        if seeds & selected:
            raise ValueError("Validation families overlap across shards")
        seeds.update(selected)
        part = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
        if len(part) != report["rows"]:
            raise ValueError("Incomplete shard rows")
        expected_cells = {tuple(cell) for cell in report["dataset"]["cells"]}
        for seed in selected:
            group = [row for row in part if row["seed"] == seed]
            if (len(group) != len(expected_cells) or
                    {(row["target_context_tokens"], row["target_dependency_distance"]) for row in group} != expected_cells):
                raise ValueError("Family is missing paired cells")
        for row in part:
            if row["sample_id"] in sample_ids or row["seed"] not in selected:
                raise ValueError("Duplicate or unexpected row")
            sample_ids.add(row["sample_id"])
        reports.append(report)
        rows.extend(part)
    if len(seeds) != expected_families or not reports:
        raise ValueError("Family count does not match the requested experiment")
    rows.sort(key=lambda row: (row["seed"], row["target_context_tokens"], row["target_dependency_distance"]))
    merged = {key: reports[0][key] for key in COMPATIBILITY_FIELDS}
    merged.update({"schema_version": 1, "purpose": "merged_validation_complete_answer_teacher_forcing",
                   "selected_seeds": sorted(seeds), "rows": len(rows),
                   "answer_tokens": sum(row["answer_token_count"] for row in rows),
                   "scoring_gpu_hours": sum(report["scoring_elapsed_seconds"] for report in reports) / 3600,
                   "peak_allocated_bytes": max(report["peak_allocated_bytes"] for report in reports),
                   "shard_jobs": [report["job_id"] for report in reports],
                   "shard_attention_checks": [report["attention_backend_checks"] for report in reports],
                   "summary": summarize(rows)})
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "rows.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    (output_dir / "summary.json").write_text(json.dumps(merged, indent=2, allow_nan=False) + "\n")
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-families", type=int, default=20)
    result = merge_runs(**vars(parser.parse_args()))
    print(json.dumps(result["summary"]["all_examples"], indent=2))


if __name__ == "__main__":
    main()
