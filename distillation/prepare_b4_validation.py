"""Prepare disjoint teacher-forced and Member A generation validation manifests."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.measure_sensitivity import prepared_record, select_rows
from data.dataset_manifest import example, read_split, sha256, supervision, write_dataset
from data.generate_retrieval import TOKEN_TOLERANCE
from distillation.kd_data import CachedKDCohort
from distillation.supervision_sources import json_file, write_json
from evaluation.benchmark import read_examples
from models.prepare_models import ROOT


def retrieval_record(row, tokenizer):
    answer = row["reference_answer"]
    prompt = row["prompt"]
    if prompt.count(row["evidence_text"]) != 1 or not row["evidence_text"].endswith(answer):
        raise ValueError("Retrieval evidence or answer does not match its source")
    return example("retrieval", "validation", row["pair_id"], row["sample_id"], "retrieval", prompt, answer,
                   row["context_tokens"], supervision(tokenizer, prompt, answer), row["seed"], "chat_formatted",
                   target_context_tokens=row["target_context_tokens"],
                   target_dependency_distance=row["target_dependency_distance"],
                   dependency_distance=row["dependency_distance"], evidence_position=row["evidence_position"])


def assert_independent(name, rows, train_groups):
    groups = {row["group_id"] for row in rows}
    if (not rows or len({row["sample_id"] for row in rows}) != len(rows)
            or any(row["split"] != "validation" or row["dataset_name"] != name for row in rows)
            or groups.intersection(train_groups)):
        raise ValueError(f"Validation groups or samples overlap or have the wrong split: {name}")
    return groups


def generation_record(name, row):
    keys = ("sample_id", "pair_id", "group_id", "split", "prompt", "prompt_format", "context_tokens")
    output = {**{key: row[key] for key in keys}, "workload": name}
    if name == "retrieval":
        output.update(reference_answer=row["reference_response"], target_context_tokens=row["target_context_tokens"],
                      target_dependency_distance=row["target_dependency_distance"], dependency_distance=row["dependency_distance"])
    return output


def context_category(row):
    return row.get("context_bucket", row.get("target_context_tokens", row["context_tokens"]))


def source_validation(args, cohort, name, pinned):
    manifest_path = ROOT / pinned["dataset_manifest_path"]
    base = json_file(manifest_path)
    payload = manifest_path.parent / base["artifact"]["path"]
    if sha256(manifest_path) != pinned["dataset_manifest_sha256"] or sha256(payload) != base["artifact"]["sha256"]:
        raise ValueError(f"B1 validation provenance mismatch: {name}")
    train_groups = {row["group_id"] for row in read_split(payload, "train")}
    if train_groups != set(base["splits"]["train"]["group_ids"]):
        raise ValueError(f"B1 training group list differs: {name}")
    if name == "retrieval" and "validation" not in base["splits"]:
        old_manifest = args.retrieval_validation / "manifest.json"
        old = json_file(old_manifest)
        source_payload = args.retrieval_validation / "paired-retrieval.jsonl"
        if (old["tokenizer"] != cohort.identity["tokenizer"] or sha256(source_payload) != old["jsonl_sha256"]):
            raise ValueError("Historical retrieval validation provenance differs")
        held = list(read_split(source_payload, "validation"))
        if {row["seed"] for row in held} != set(old["split_seeds"]["validation"]):
            raise ValueError("Historical validation seeds differ from the manifest")
        chosen = select_rows(held, groups=2, seed=42)
        rows = [retrieval_record(row, cohort.tokenizer) for row in chosen]
        source = {"type": "frozen_v3_validation_converted_to_b1", "manifest_sha256": sha256(old_manifest),
                  "payload_sha256": old["jsonl_sha256"], "b1_training_manifest_sha256": sha256(manifest_path)}
    else:
        held = list(read_split(payload, "validation"))
        if (len(held) != base["splits"]["validation"]["examples"]
                or {row["group_id"] for row in held} != set(base["splits"]["validation"]["group_ids"])):
            raise ValueError(f"B1 validation rows differ from their manifest: {name}")
        rows = select_rows(held, groups=2, seed=42) if name == "retrieval" else select_rows(held, per_length=3, seed=42)
        source = {"type": "frozen_b1_validation_subset", "manifest_sha256": sha256(manifest_path),
                  "payload_sha256": base["artifact"]["sha256"]}
    groups = assert_independent(name, rows, train_groups)
    if not {r["group_id"] for r in cohort.index if r["dataset"] == name} <= train_groups:
        raise ValueError(f"Pilot training group missing from the B1 source: {name}")
    return base, rows, source, groups, len(train_groups)


def write_generation(path, name, rows):
    records = [generation_record(name, row) for row in rows]
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
    # Member A uses exact prompts and keeps the evaluation reference in a separate field.
    return records


def run(args):
    cohort = CachedKDCohort.from_profile(args.raw_dir, "pilot", args.statistics)
    pair = json_file(ROOT / "configs/model-pair.json")
    args.output.mkdir(parents=True, exist_ok=False)
    generation_dir = args.output / "generation"
    generation_dir.mkdir()
    data, generation = {}, {}
    horizons = {"retrieval": 16, "pg19": 128, "ultrachat": 64}
    for source in cohort.sources:
        name = source["run"].removesuffix("-pilot")
        base, rows, origin, groups, training_count = source_validation(args, cohort, name, source)
        for row in rows:
            prepared_record(cohort.tokenizer, row)
            if row["context_tokens"] > pair["context_limit"] + TOKEN_TOLERANCE:
                raise ValueError(f"Inference context exceeds Member A's configured range: {row['sample_id']}")
            if name != "retrieval" and row["reference_response"] in row["prompt"]:
                raise ValueError(f"A reference response is present in the inference prefix: {row['sample_id']}")
        dataset_dir = args.output / name
        manifest = write_dataset(dataset_dir, rows, {
            "dataset_name": name, "dataset_version": base["dataset_version"], "profile": "b4a-validation",
            "max_sequence_tokens": base["max_sequence_tokens"], "tokenizer": base["tokenizer"], "source": origin,
        }, cohort.tokenizer)
        path = generation_dir / f"{name}.jsonl"
        records = write_generation(path, name, rows)
        if read_examples(cohort.tokenizer, path, split="validation") != records:
            raise ValueError(f"Member A would read different validation prompts for {name}")
        stats = manifest["splits"]["validation"]
        data[name] = {"manifest": f"{name}/manifest.json", "manifest_sha256": sha256(dataset_dir / "manifest.json"),
                      "payload_sha256": manifest["artifact"]["sha256"], "source": origin,
                      "examples": stats["examples"], "supervised_positions": stats["supervised_tokens"],
                      "source_groups": sorted(groups), "b1_training_groups_checked": training_count,
                      "context_categories": dict(Counter(str(context_category(row)) for row in rows)),
                      "distance_cells": stats["cells"],
                      "rows": [{"sample_id": r["sample_id"], "group_id": r["group_id"], "context_tokens": r["context_tokens"],
                                "context_category": context_category(r),
                                "supervised_positions": r["response_tokens"], "prompt_sha256": hashlib.sha256(r["prompt"].encode()).hexdigest()}
                               for r in rows]}
        generation[name] = {"file": f"generation/{name}.jsonl", "sha256": sha256(path), "examples": len(records),
                            "max_new_tokens": horizons[name], "settings": {"warmup": 1, "repeats": 3, "draft_lengths": [1, 4, 8]}}
    write_json(args.output / "validation.json", {
        "split": "validation", "model_and_tokenizer": cohort.identity, "datasets": data,
        "sensitivity": {"scorer": "analysis.measure_sensitivity", "window": 512, "position_policy": "preserved",
                        "batch_size": 1, "store_examples": 0, "normalization_sha256": cohort.normalization_sha256,
                        "raw_training_quintile_edges": {name: np.percentile(cohort.raw[cohort.datasets == name], [20, 40, 60, 80]).tolist()
                                                         for name in data},
                        "quantile_tie_policy": "Assign equal-to-edge values to the lowest matching bin. Report empty bins."},
        "aggregation": {"position_metrics": ["KL(teacher || draft)", "0.5 * sum(abs(p_teacher - p_draft))", "argmax equality"],
                        "pooled": "Sum per-position metrics and divide by the number of positions in each stratum.",
                        "group_macro": "Also compute a mean per source group and average groups equally within each dataset.",
                        "strata": ["dataset", "context category", "retrieval distance", "training-fitted sensitivity quintile",
                                   "retrieval all-reference teacher-correct versus incorrect", "UltraChat short-context categories"],
                        "paired_uncertainty": "Paired 95% intervals using 2000 source-group bootstrap draws with seed 42. Report counts and suppress intervals for fewer than two groups."},
    })
    handoff = {
        "split": "validation", "models": {"target": pair["target"], "draft": pair["draft"]},
        "tokenizer": cohort.identity["tokenizer"], "precision": "float32", "evaluator": "evaluation.benchmark",
        "generation": generation, "evaluator_prompt_policy": "Exact raw_text or chat_formatted prefix. Retrieval retains in-prompt evidence and keeps its answer field out of model input.",
        "methods": {"reference": "target-only", "draft_baseline": "M0", "trained": "Validated adapter via evaluation.adapters.load_adapter"},
        "metrics": {"proposal_acceptance": "accepted_tokens / proposed_tokens", "accepted_per_verification": "accepted_tokens / verification rounds",
                    "committed_per_verification": "sum(accepted + correction + bonus across rounds) / verification rounds",
                    "greedy_output_equivalence": "Exact token IDs against the same frozen target on every timed request",
                    "decode_latency_and_throughput": "decode_seconds and output_tokens / decode_seconds",
                    "end_to_end_latency": "prefill_seconds + decode_seconds"},
    }
    write_json(args.output / "member-a.json", handoff)
    write_json(generation_dir / "manifest.json", {**handoff, "generation": {
        key: {**entry, "file": Path(entry["file"]).name} for key, entry in generation.items()}})
    print({name: (value["examples"], value["supervised_positions"]) for name, value in data.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--statistics", type=Path, default=Path("results/summaries/b2c-statistics.json"))
    parser.add_argument("--retrieval-validation", type=Path, default=Path("data/generated/b2a-historical-v3"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
