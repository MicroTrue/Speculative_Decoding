"""Execute a disposable B5 smoke or explicitly run one frozen B5-B method."""

import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data.dataset_manifest import sha256
from distillation.b4b_experiment import audit_metrics, gpu_status, validate_checkpoint
from distillation.kd_data import CachedKDCohort
from distillation.kd_training import TrainingState
from distillation.prepare_b5a3 import METHODS, score_dirs, weight_configs
from distillation.supervision_sources import json_file, json_lines, write_json
from distillation.train_cached_kd import cache_fingerprint, run, training_parser
from evaluation.adapters import adapter_manifest


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "handoff.json")


def plan_config(plan):
    config = json_file(plan / "experiments.json")
    if (tuple(config["methods"]) != METHODS or config["phase"] != "B5" or config["status"] != "prepared_only"
            or any(sha256(plan / p) != digest for p, digest in config["input_fingerprints"].items())
            or sha256(plan / "cohort.json") != config["cohort_sha256"] or sha256(plan / "order.json") != config["order_sha256"]
            or sha256(plan / config["initial_adapter"]["path"]) != config["initial_adapter"]["sha256"]):
        raise ValueError("Frozen B5 plan or initial adapter differs")
    return config


def trainer_args(args, config, smoke):
    plan = args.plan
    training = config["training"]
    lora = config["lora"]
    options = ["--profile", "b5", "--cohort-manifest", str(plan / "cohort.json"),
               "--order-manifest", str(plan / ("smoke-order.json" if smoke else "order.json")),
               "--initial-adapter", str(plan / config["initial_adapter"]["path"]),
               "--expected-initialization-id", config["initial_adapter"]["tensor_sha256"],
               "--output-dir", str(args.output), "--device", "cuda:0", "--deterministic", "--trace-updates", "--profile-compute",
               "--gradient-checkpointing", "--target-modules", *lora["target_modules"]]
    for key in ("microbatch_size", "accumulation_steps", "learning_rate", "weight_decay", "gradient_clip", "seed",
                "max_updates", "warmup_updates", "scheduler"):
        options += [f"--{key.replace('_', '-')}", str(training[key])]
    for flag, key in (("--rank", "rank"), ("--lora-alpha", "alpha"), ("--lora-dropout", "dropout")):
        options += [flag, str(lora[key])]
    options += config["weightings"]["1.0"][args.method]["cli"]
    if args.source_commit is not None:
        options += ["--source-commit", args.source_commit]
    if smoke:
        index = json_file(plan / "cohort.json")["rows"]
        window = json_file(plan / "windows.json")["smoke_window"]["indices"]
        longest = max((index[i] for i in window), key=lambda r: r["input_tokens"])
        options += ["--stop-after-update", "1", "--diagnostic-sample-id", longest["sample_id"], "--verify-reload"]
    else:
        for budget in config["scheduled_checkpoints"].values():
            options += ["--save-at-update", str(budget["updates"])]
    if args.resume:
        options += ["--resume", str(args.resume)]
    return training_parser().parse_args(options)


def inference_export(checkpoint, output, config, method, passes=None):
    """Export Member A's loader files and portable checksums."""
    manifest = json_file(checkpoint / "checkpoint.json")
    artifacts = manifest["artifacts"]
    required = {*ADAPTER_FILES, "trainer_state.pt"}
    if (manifest["schema_version"] != 1 or not required <= artifacts.keys() or artifacts.keys() - required - {"README.md"}
            or any(sha256(checkpoint / path) != digest for path, digest in artifacts.items())):
        raise ValueError("Checkpoint artifacts do not match the source manifest")
    pair = config["models"]
    handoff = adapter_manifest(checkpoint, pair)
    provenance = manifest["provenance"]
    approved = config["weightings"]["1.0"][method]
    expected_weights = {**approved["configuration"], "effective_alpha": approved["effective_alpha"], "weights_sha256": approved["weights_sha256"]}
    if (handoff["variant"] != method or handoff["initialization_id"] != config["initial_adapter"]["tensor_sha256"]
            or provenance["cohort_sha256"] != config["cohort_sha256"] or provenance["teacher_cache"] != config["cache"]
            or provenance["weighting"] != expected_weights or provenance["precision"] != config["precision"]
            or provenance["lora"] != config["lora"] or provenance["training"] != config["training"]):
        raise ValueError("Checkpoint model, initialization, cohort, weights or settings differ")
    if passes is not None:
        budget = config["scheduled_checkpoints"][str(passes)]
        if (provenance["order_sha256"] != config["order_sha256"]
                or (handoff["optimizer_steps"], handoff["training_tokens"], handoff["processed_input_tokens"]) !=
                (budget["updates"], budget["supervised_positions"], budget["processed_input_tokens"])):
            raise ValueError("Checkpoint does not meet the frozen pass budget")
        verified = json_file(checkpoint.parent / f"validated-{checkpoint.name}.json")
        if (verified["validation_status"] != "passed" or verified["adapter_sha256"] != handoff["adapter_sha256"]
                or verified["method"] != method or verified["passes"] != passes):
            raise ValueError("Production checkpoint has no matching budget/reload check")
    elif handoff["optimizer_steps"] != 1 or provenance["order_sha256"] != config["input_fingerprints"]["smoke-order.json"]:
        raise ValueError("The disposable export must use the frozen one-update smoke order")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".b5-export-", dir=output.parent) as scratch:
        stage = Path(scratch) / "adapter"
        stage.mkdir()
        for name in ADAPTER_FILES:
            shutil.copyfile(checkpoint / name, stage / name)
        copied = adapter_manifest(stage, pair)
        for name in ADAPTER_FILES:
            if sha256(stage / name) != artifacts[name]:
                raise ValueError("Copied export does not match its committed source")
        result = {"status": "production" if passes else "disposable_smoke_only", "method": method, "passes": passes,
                  "updates": handoff["optimizer_steps"], "adapter_sha256": copied["verified_adapter_sha256"],
                  "validation_analysis_sha256": config["input_fingerprints"]["validation.json"],
                  "source_checkpoint_manifest_sha256": sha256(checkpoint / "checkpoint.json"),
                  "training_cohort_sha256": provenance["cohort_sha256"], "training_order_sha256": provenance["order_sha256"],
                  "models": pair, "files": {name: {"bytes": (stage / name).stat().st_size, "sha256": artifacts[name]} for name in ADAPTER_FILES}}
        write_json(stage / "export-manifest.json", result)
        stage.rename(output)
    return result


def execute(args, smoke):
    config = plan_config(args.plan)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        raise ValueError("CUDA_VISIBLE_DEVICES must pin the requested physical RTX 5090 UUID")
    gpu = gpu_status(args.gpu_uuid)
    cohort = CachedKDCohort(args.supervision_root / "cache", score_dirs(args.supervision_root, "train"),
                            args.plan / "normalization.json", random_dir=args.plan / "random-control")
    if cache_fingerprint(cohort) != config["cache"]:
        raise ValueError("The training cache differs from B5-A3")
    with np.load(args.plan / "primary-weights.npz", allow_pickle=False) as frozen:
        weights = cohort.dataset(weight_configs()[args.method]).plan.values
        np.testing.assert_array_equal(weights, frozen[args.method])
    options = trainer_args(args, config, smoke)
    windows = json_file(args.plan / "windows.json")
    prefix = []
    if args.resume:
        if smoke or not args.metrics_prefix:
            raise ValueError("A production resume requires the prior metric files through its checkpoint")
        saved = torch.load(args.resume / "trainer_state.pt", map_location="cpu", weights_only=True)
        state = TrainingState(**saved["state"])
        prefix = [row for path in args.metrics_prefix for row in json_lines(path)][:state.updates]
        audit_metrics(prefix, windows["interleaved"]["windows"][:state.updates], args.method, config["training"]["learning_rate"])

    def checkpoint(path, state, provenance):
        validate_checkpoint(path, state, provenance, config, windows["interleaved"]["windows"], gpu, prefix)

    run(options, checkpoint_validator=None if smoke else checkpoint, cohort=cohort)
    if smoke:
        events = json_lines(args.output / "metrics.jsonl")
        audit_metrics(events, [windows["smoke_window"]], args.method, config["training"]["learning_rate"])
        summary = json_file(args.output / "summary.json")
        if (summary["updates"] != 1 or not summary["frozen_unchanged"] or not summary["adapter_changed"]
                or summary["reload_validation"]["adapter_tensors_exact"] != 192
                or summary["peak_gpu_reserved_bytes"] > gpu["free_memory_bytes"]
                or sha256(args.plan / config["initial_adapter"]["path"]) != config["initial_adapter"]["sha256"]):
            raise ValueError("B5 disposable update or checkpoint reload failed")
        exported = inference_export(args.output / "step-000001", args.output / "inference-probe", config, args.method)
        write_json(args.output / "readiness.json", {"status": "passed", "purpose": "disposable_smoke_only", "method": args.method,
                   "gpu": gpu, "metric": events[0], "summary": summary, "inference_probe": exported})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "export"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--supervision-root", type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--source-commit", help="Git base commit from the source checkout, for deployments without .git")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--metrics-prefix", type=Path, action="append")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--pass-count", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.action == "export":
        if args.checkpoint is None or args.pass_count is None:
            parser.error("Export requires --checkpoint and --pass-count for a verified comparative checkpoint")
        inference_export(args.checkpoint, args.output, plan_config(args.plan), args.method, args.pass_count)
    else:
        if args.supervision_root is None or args.gpu_uuid is None:
            parser.error("A GPU run needs --supervision-root and --gpu-uuid")
        execute(args, args.action == "smoke")


if __name__ == "__main__":
    main()
