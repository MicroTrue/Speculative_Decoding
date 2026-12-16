"""Join bounded measurements to frozen B4-A training and validation plans."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.sensitivity_report import read_run
from data.dataset_manifest import read_split, sha256
from distillation.sensitivity_weights import normalize, percentiles
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, json_lines, run_identity, validate_alignment, write_json


def training_measurements(directory, cohort, experiments):
    times, cases = {}, {}
    for band in (2048, 4096, 8192):
        for dataset in ("retrieval", "pg19"):
            name = f"{dataset}-{band}"
            root = directory / name
            summary = json_file(root / "summary.json")
            provenance = json_file(root / "run.json")
            events = json_lines(root / "metrics.jsonl")
            if (len(events) != 1 or summary["updates"] != 1 or not summary["frozen_unchanged"]
                    or not summary["adapter_changed"] or summary["nonfinite_events"]
                    or events[0]["gradient_norm"] <= 0 or provenance["teacher_cache"] != cohort["teacher_cache"]
                    or provenance["initialization_id"] != experiments["initial_adapter"]["tensor_sha256"]):
                raise ValueError(f"Long-context implementation check did not pass: {name}")
            times[(dataset, band)] = summary["wall_seconds"]
            cases[name] = {**summary, "gradient_norm": events[0]["gradient_norm"], "sample_id": provenance["sample_ids"][0],
                           "input_tokens_per_second": summary["input_tokens"] / summary["wall_seconds"],
                           "supervised_tokens_per_second": summary["supervised_tokens"] / summary["wall_seconds"]}
    predicted = Counter()
    for row in cohort["rows"]:
        method = ((row["dataset"], max(2048, row["context_category"])) if row["dataset"] in {"pg19", "retrieval"}
                  else ("pg19", 4096))
        predicted[row["dataset"]] += times[method]
    pass_seconds = sum(predicted.values())
    checkpoint_bytes = max(row["final_checkpoint_bytes"] for row in cases.values())
    return cases, {"dataset_window_seconds_per_pass": dict(predicted), "window_seconds_per_pass": pass_seconds,
                   "planning_seconds_per_pass_with_20_percent_margin": pass_seconds * 1.2,
                   "seconds_per_method_by_pass_count_with_margin": {p: pass_seconds * 1.2 * int(p) for p in ("1", "3", "5")},
                   "gpu_hours_six_five_pass_runs_with_margin": pass_seconds * 1.2 * 5 * 6 / 3600,
                   "checkpoint_bytes_each": checkpoint_bytes, "checkpoint_bytes_all_methods_and_boundaries": checkpoint_bytes * 6 * 3,
                   "max_allocated_bytes_observed": max(row["peak_gpu_allocated_bytes"] for row in cases.values()),
                   "max_reserved_bytes_observed": max(row["peak_gpu_reserved_bytes"] for row in cases.values())}


def validation_measurements(directory, scored, fit):
    plan = json_file(directory / "validation.json")
    if sha256(fit) != plan["sensitivity"]["normalization_sha256"]:
        raise ValueError("Validation normalization differs from the frozen training fit")
    normalization = json_file(fit)
    result = {}
    for name, expected in plan["datasets"].items():
        source_dir = directory / name
        payload = source_dir / "examples.jsonl"
        source = {row["sample_id"]: row for row in read_split(payload, "validation")}
        meta, rows = read_run(scored / name)
        if (sha256(source_dir / "manifest.json") != expected["manifest_sha256"]
                or sha256(payload) != expected["payload_sha256"]
                or meta["dataset_manifest_sha256"] != expected["manifest_sha256"]
                or meta["dataset_payload_sha256"] != expected["payload_sha256"]
                or meta["configuration"]["split"] != "validation" or run_identity(meta, DEFAULT_WINDOW) != plan["model_and_tokenizer"]
                or [x["sample_id"] for x in rows] != [x["sample_id"] for x in expected["rows"]]):
            raise ValueError(f"Held-out sensitivity scores differ from the frozen validation manifest: {name}")
        for row in rows:
            validate_alignment(source[row["sample_id"]], row, DEFAULT_WINDOW, meta["vocabulary_size"])
        raw = np.concatenate([row["local"][DEFAULT_WINDOW]["kl"] for row in rows])
        normalized, clipped = normalize(raw, np.full(len(raw), name), normalization, "global", "linear", 95)
        edges = plan["sensitivity"]["raw_training_quintile_edges"][name]
        counts = np.bincount(np.searchsorted(edges, raw, side="left"), minlength=5)
        result[name] = {"examples": len(rows), "positions": len(raw), "teacher_correct_examples": sum(row["all_tokens_correct_teacher_forced"] for row in rows),
                        "raw_sensitivity": percentiles(raw), "normalized_sensitivity": percentiles(normalized),
                        "clipped_positions": int(clipped.sum()), "counts_by_training_quintile": counts.tolist(),
                        "score_sha256": meta["artifacts"]["rows.jsonl"]["sha256"],
                        **{key: meta[key] for key in ("elapsed_seconds", "gpu_hours", "peak_allocated_bytes", "peak_reserved_bytes", "storage_bytes")}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-plan", type=Path, default=Path("configs/b4/full-pilot"))
    parser.add_argument("--long-checks", type=Path, required=True)
    parser.add_argument("--validation", type=Path, default=Path("data/processed/b4a-validation-final"))
    parser.add_argument("--validation-scores", type=Path, default=Path("results/raw/b4a-sensitivity"))
    parser.add_argument("--normalization", type=Path, default=Path("results/raw/b2b/fit/normalization.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cases, estimate = training_measurements(args.long_checks, json_file(args.training_plan / "cohort.json"),
                                            json_file(args.training_plan / "experiments.json"))
    validation = validation_measurements(args.validation, args.validation_scores, args.normalization)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"long_training_checks": cases, "training_estimates": estimate, "validation_sensitivity": validation})
    print(estimate, flush=True)


if __name__ == "__main__":
    main()
