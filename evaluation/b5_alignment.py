"""Score frozen B5 validation and the historical B4 cohort using the FP32 evaluator."""

import argparse
import os
from pathlib import Path
import shutil

from data.dataset_manifest import read_split, sha256
from distillation.b5_checkpoints import evaluation_entries
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, validate_alignment, write_json
from evaluation.b4c_alignment import score_examples, validation_examples
from evaluation.b5_validation import frozen_observations
from models.prepare_models import MODEL_CONFIG


def validation_samples(protocol, dataset_root, supervision, pair):
    index = dataset_root / "validation.json"
    index_data = json_file(index)
    if sha256(index) != protocol["frozen_validation_sha256"] or index_data["models"] != pair:
        raise ValueError("Frozen B5 validation index or model revisions differ")
    payloads = {}
    for workload, expected in protocol["datasets"].items():
        path = dataset_root / expected["manifest"]
        manifest = json_file(path)
        payload = path.parent / manifest["artifact"]["path"]
        if (sha256(path) != expected["manifest_sha256"] or sha256(payload) != expected["payload_sha256"]
                or set(manifest["splits"]) != {"validation"} or manifest["tokenizer"] != index_data["tokenizer"]):
            raise ValueError(f"Frozen B5 validation payload differs: {workload}")
        rows = list(read_split(payload, "validation"))
        payloads[workload] = {row["sample_id"]: row for row in rows}
        if (len(rows), len(payloads[workload]), len({r["group_id"] for r in rows}),
                sum(r["response_tokens"] for r in rows)) != (
                expected["examples"], expected["examples"], expected["independent_groups"], expected["supervised_positions"]):
            raise ValueError(f"Frozen B5 validation budget differs: {workload}")
    for fixed, observation in frozen_observations(protocol, supervision / "scores"):
        row = payloads[fixed["dataset"]].pop(fixed["sample_id"])
        validate_alignment(row, observation, DEFAULT_WINDOW, 151936)
        yield row, observation["teacher_argmax"], fixed
    if any(payloads.values()):
        raise ValueError("Missing B5 frozen validation score")


def score(args):
    pair = json_file(MODEL_CONFIG)
    path = args.plan / "validation.json"
    protocol = json_file(path)
    if not 0 <= args.partition < args.partitions:
        raise ValueError("Invalid validation partition")
    if args.device == "cuda" and (not args.gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the selected physical GPU UUID")
    historical = args.cohort == "b4"
    if historical:
        path = args.b4_validation / "validation.json"
        if sha256(path) != protocol["historical_b4_validation_sha256"]:
            raise ValueError("Historical B4 validation index has changed")
        examples = list(validation_examples(args.b4_validation, args.b4_scores, pair))
        budget = (34, 5162)
    else:
        examples = list(validation_samples(protocol, args.dataset_root, args.supervision_root, pair))
        budget = (521, 57373)
    if (len(examples), sum(len(fixed["positions"]) for _, _, fixed in examples)) != budget:
        raise ValueError(f"Frozen validation budget differs for {args.cohort}")
    entries, audit = evaluation_entries(args.checkpoint_index, args.plan)
    score_examples(args, pair, entries, examples[args.partition::args.partitions], {
        "training_audit": audit, "checkpoint_index_sha256": sha256(args.checkpoint_index),
        "validation_sha256": sha256(path), "cohort": args.cohort, "partition": args.partition,
        "partitions": args.partitions, "physical_gpu_uuid": args.gpu_uuid,
    })


def merge(parts, output):
    runs = []
    for part in parts:
        provenance = json_file(part / "provenance.json")
        summary = json_file(part / "summary.json")
        rows = part / "rows.jsonl"
        if sha256(rows) != summary["rows_sha256"]:
            raise ValueError(f"Score file differs from its completion record: {part}")
        runs.append((provenance, summary, rows))
    runs.sort(key=lambda run: run[0]["partition"])
    shared = ("models", "training_audit", "checkpoint_index_sha256", "validation_sha256", "cohort", "partitions",
              "precision", "attention_backend", "tf32_enabled", "teacher_distribution_reuse")
    common = {key: runs[0][0][key] for key in shared}
    if ([meta["partition"] for meta, _, _ in runs] != list(range(common["partitions"]))
            or any({key: meta[key] for key in shared} != common for meta, _, _ in runs)
            or len({summary["variants"] for _, summary, _ in runs}) != 1):
        raise ValueError("Incomplete or incompatible validation partitions")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "rows.jsonl").open("xb") as destination:
        for _, _, path in runs:
            with path.open("rb") as source:
                shutil.copyfileobj(source, destination)
    write_json(output / "provenance.json", {**common, "workers": [meta for meta, _, _ in runs]})
    totals = {key: sum(summary[key] for _, summary, _ in runs) for key in (
        "examples", "rows", "positions_per_variant", "teacher_top1_changes_from_frozen", "elapsed_seconds", "total_seconds",
    )}
    write_json(output / "summary.json", {
        **totals, "variants": runs[0][1]["variants"], "rows_sha256": sha256(output / "rows.jsonl"),
        "workers": [summary for _, summary, _ in runs],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--cohort", choices=("b4", "b5"), default="b5")
    scoring.add_argument("--plan", type=Path, required=True)
    scoring.add_argument("--checkpoint-index", type=Path, required=True)
    scoring.add_argument("--supervision-root", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--dataset-root", type=Path, default=Path("data/processed/b5a1"))
    scoring.add_argument("--b4-validation", type=Path, default=Path("data/processed/b4a-validation-final"))
    scoring.add_argument("--b4-scores", type=Path, default=Path("results/raw/b4a-sensitivity"))
    scoring.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    scoring.add_argument("--cpu-threads", type=int, default=2)
    scoring.add_argument("--offload-between-models", action="store_true")
    scoring.add_argument("--gpu-memory-mib", type=int)
    scoring.add_argument("--gpu-uuid")
    scoring.add_argument("--partition", type=int, default=0)
    scoring.add_argument("--partitions", type=int, default=1)
    merging = commands.add_parser("merge")
    merging.add_argument("--part", type=Path, required=True, action="append")
    merging.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "merge":
        merge(args.part, args.output)
    else:
        score(args)


if __name__ == "__main__":
    main()
