"""Execute and audit the frozen B4-B full-pilot comparison."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

from data.dataset_manifest import sha256
from distillation.kd_data import CachedKDCohort
from distillation.kd_student import load_draft
from distillation.prepare_b4a import describe_windows, initial_fingerprint, interleave, plans_for
from distillation.kd_training import epoch_order
from distillation.supervision_sources import json_file, json_lines, write_json
from distillation.train_cached_kd import cache_fingerprint, run, training_parser
from evaluation.adapters import load_adapter
from models.prepare_models import MODEL_CONFIG


METHODS = ("M2", "M3", "M3-Random", "M4", "M5", "M-Entropy")
PLAN = Path("configs/b4/full-pilot")
STATISTICS = Path("results/summaries/b2c-statistics.json")
RAW_DIR = Path("results/raw")
PLAN_FILES = ("cohort.json", "order.json", "windows.json", "experiments.json", "training-mixture.json")


def gpu_status(uuid):
    result = subprocess.check_output(["nvidia-smi", "-i", uuid,
                                      "--query-gpu=uuid,name,memory.free,utilization.gpu",
                                      "--format=csv,noheader,nounits"], text=True)
    physical, name, memory, utilization = [value.strip() for value in result.split(",")]
    if physical != uuid or "RTX 5090" not in name:
        raise ValueError("Select the physical UUID of an RTX 5090")
    return {"uuid": uuid, "name": name, "free_memory_bytes": int(memory) * 2**20, "utilization_percent": int(utilization)}


def preflight(root):
    config = json_file(PLAN / "experiments.json")
    frozen = json_file(PLAN / "cohort.json")
    ordering = json_file(PLAN / "order.json")
    planned = json_file(PLAN / "windows.json")
    cohort = CachedKDCohort.from_profile(RAW_DIR, "pilot", STATISTICS)
    initial = config["initial_adapter"]
    if (sha256(PLAN / "cohort.json") != config["cohort_sha256"] or ordering["cohort_sha256"] != config["cohort_sha256"]
            or sha256(PLAN / "order.json") != config["order_sha256"] or sha256(initial["path"]) != initial["sha256"]
            or initial_fingerprint(initial["path"]) != initial["tensor_sha256"] or config["models"] != json_file(MODEL_CONFIG)
            or cohort.identity["tokenizer"] != config["models"]["target"] or cache_fingerprint(cohort) != frozen["teacher_cache"]
            or cohort.sources != frozen["data_sources"] or sha256(STATISTICS) != frozen["b2c_statistics_sha256"]
            or cohort.normalization_sha256 != frozen["sensitivity_sha256"]):
        raise ValueError("Frozen cohorts, model revisions or initialization differ")
    dataset = cohort.dataset()
    if (len(dataset), sum(len(row["positions"]) for row in dataset.index), sum(row["positions"][-1] for row in dataset.index)) != (117, 7443, 518482):
        raise ValueError("Full-pilot exposure differs")
    for i, frozen_row in enumerate(frozen["rows"]):
        sample = dataset[i]
        if (sample.sample_id != frozen_row["sample_id"] or sample.group_id != frozen_row["group_id"]
                or list(sample.positions) != frozen_row["positions"] or list(sample.reference_ids) != frozen_row["reference_ids"]
                or len(sample.input_ids) != frozen_row["input_tokens"]):
            raise ValueError("Cached row differs from the B4 cohort")
    base = list(range(len(dataset)))
    natural = [epoch_order(base, config["training"]["seed"], i) for i in range(5)]
    interleaved = [interleave(dataset.index, order, config["training"]["accumulation_steps"]) for order in natural]
    if interleaved != ordering["orders"] or ordering["sample_ids"] != [row["sample_id"] for row in dataset.index]:
        raise ValueError("B4 frozen order cannot be reproduced")
    both = {str(alpha): plans_for(cohort, alpha) for alpha in (1.0, 0.5)}
    if any(describe_windows(cohort, order, both) != planned[label]["windows"]
           for label, order in (("natural", natural), ("interleaved", interleaved))):
        raise ValueError("Frozen window details or denominators differ")
    for name, plan in both["1.0"].items():
        expected = config["weightings"]["1.0"][name]
        if (hashlib.sha256(plan.values.astype("<f8", copy=False).tobytes()).hexdigest() != expected["weights_sha256"]
                or plan.alpha != expected["effective_alpha"]):
            raise ValueError(f"Frozen weight plan differs for {name}")
    if not all(len(w["dataset_examples"]) == 3 for w in planned["interleaved"]["windows"]):
        raise ValueError("The interleaved windows do not cover all three workloads")
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan").mkdir()
    for name in PLAN_FILES:
        shutil.copyfile(PLAN / name, root / "plan" / name)
    evidence = json_file(Path("results/summaries/b4a-evidence.json"))
    record = {"plan_sha256": {name: sha256(PLAN / name) for name in PLAN_FILES},
              "initial_adapter": initial, "cache": frozen["teacher_cache"], "models": config["models"],
              "tokenizer": cohort.identity["tokenizer"], "free_storage_bytes": shutil.disk_usage(root).free,
              "max_reserved_bytes_b4a": evidence["training_estimates"]["max_reserved_bytes_observed"],
              "estimated_checkpoint_bytes": evidence["training_estimates"]["checkpoint_bytes_all_methods_and_boundaries"],
              "actual_shards_verified": len(dataset), "first_pass": config["scheduled_checkpoints"]["1"]}
    write_json(root / "preflight.json", record)
    print(f"Verified the full pilot and six weight vectors. Output root is {root}", flush=True)


def snapshot(root):
    record = json_file(root / "preflight.json")
    plan = root / "plan"
    for name, expected in record["plan_sha256"].items():
        if sha256(plan / name) != expected or sha256(PLAN / name) != expected:
            raise ValueError(f"Frozen experiment artifact changed: {name}")
    if sha256(record["initial_adapter"]["path"]) != record["initial_adapter"]["sha256"]:
        raise ValueError("Frozen common initialization changed")
    return record, plan, json_file(plan / "experiments.json")


def audit_metrics(metrics, windows, method, learning_rate):
    if len(metrics) != len(windows):
        raise ValueError("The number of completed updates differs from the frozen schedule")
    for recorded, expected in zip(metrics, windows):
        numbers = ("weighted_kd", "unweighted_kd", "weighted_numerator", "unweighted_numerator", "weight_denominator",
                   "gradient_norm", "learning_rate", "wall_seconds", "cache_read_seconds", "forward_backward_seconds", "optimizer_seconds")
        den = expected["weight_denominators_fp32"]["1.0"][method]
        if (recorded["event"] != "update" or recorded["updates"] != expected["update"]
                or recorded["sample_indices"] != expected["indices"] or recorded["examples"] != expected["examples"]
                or recorded["input_tokens"] != expected["input_tokens"] or recorded["supervised_tokens"] != expected["supervised_positions"]
                or {name: row["examples"] for name, row in recorded["exposure"].items()} != expected["dataset_examples"]
                or {name: row["supervised_tokens"] for name, row in recorded["exposure"].items()} != expected["dataset_supervised"]
                or not all(math.isfinite(recorded[key]) for key in numbers) or recorded["nonfinite_events"]
                # NumPy and CUDA may sum the identical FP32 weights in a different order.
                or not math.isclose(recorded["weight_denominator"], den, abs_tol=1e-4, rel_tol=5e-7)
                or not math.isclose(recorded["weighted_kd"], recorded["weighted_numerator"] / recorded["weight_denominator"], abs_tol=1e-10)
                or not math.isclose(recorded["unweighted_kd"], recorded["unweighted_numerator"] / recorded["supervised_tokens"], abs_tol=1e-10)
                or recorded["learning_rate"] != learning_rate or recorded["gradient_norm"] <= 0
                or min(recorded[key] for key in numbers[-4:]) <= 0 or len(recorded["adapter_sha256"]) != 64):
            raise ValueError(f"Metrics diverged for {method} at update {expected['update']}")


def validate_checkpoint(path, state, provenance, config, windows, gpu, prefix=()):
    manifest = json_file(path / "checkpoint.json")
    required = {"adapter_config.json", "adapter_model.safetensors", "handoff.json", "trainer_state.pt"}
    checksums = manifest["artifacts"]
    if (manifest["schema_version"] != 1 or manifest["provenance"] != provenance or not required <= checksums.keys()
            or set(checksums) - required - {"README.md"} or any(sha256(path / name) != expected for name, expected in checksums.items())):
        raise ValueError(f"Incomplete or damaged checkpoint: {path}")
    method = provenance["weighting"]["mechanism"]
    plan = config["weightings"]["1.0"][method]
    if (provenance["initialization_id"] != config["initial_adapter"]["tensor_sha256"]
            or provenance["initial_adapter_sha256"] != config["initial_adapter"]["sha256"]
            or provenance["cohort_sha256"] != config["cohort_sha256"] or provenance["order_sha256"] != config["order_sha256"]
            or provenance["weighting"] != {**plan["configuration"], "effective_alpha": plan["effective_alpha"], "weights_sha256": plan["weights_sha256"]}
            or provenance["training"] != {**config["training"], "trace_updates": True, "profile_compute": True}
            or provenance["lora"] != config["lora"] or provenance["precision"] != config["precision"]
            or not provenance["deterministic_algorithms"]):
        raise ValueError("Checkpoint experiment settings differ from the freeze")
    payload = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=True)
    epochs = state.epoch
    budget = config["scheduled_checkpoints"][str(epochs)]
    if (state.updates != budget["updates"] or state.offset or payload["scheduler"]["last_epoch"] != state.updates
            or payload["state"]["updates"] != state.updates or not payload["optimizer"]["state"]
            or (state.examples, state.input_tokens, state.supervised_tokens) !=
            (budget["examples"], budget["processed_input_tokens"], budget["supervised_positions"])
            or state.peak_gpu_reserved_bytes > gpu["free_memory_bytes"]):
        raise ValueError("Checkpoint optimizer, update cursor, memory, or exposure differs")
    metrics = [*prefix, *json_lines(path.parent / "metrics.jsonl")]
    audit_metrics(metrics, windows[:state.updates], method, config["training"]["learning_rate"])
    adapter, handoff = load_adapter(load_draft(config["models"]["draft"]), path, config["models"])
    stored = load_file(path / "adapter_model.safetensors")
    actual = get_peft_model_state_dict(adapter, save_embedding_layers=False)
    if (actual.keys() != stored.keys() or any(not torch.equal(actual[key], tensor) or not torch.isfinite(tensor).all()
                                             for key, tensor in stored.items())
            or any(p.requires_grad for p in adapter.parameters())
            or handoff["training_tokens"] != state.supervised_tokens or handoff["processed_input_tokens"] != state.input_tokens
            or handoff["optimizer_steps"] != state.updates or handoff["initialization_id"] != provenance["initialization_id"]
            or metrics[-1]["adapter_sha256"] == provenance["initialization_id"]):
        raise ValueError(f"Member A reload or handoff fingerprint differs: {path}")
    result = {"validation_status": "passed", "method": method, "alpha": plan["effective_alpha"],
              "weighting": provenance["weighting"], "passes": epochs, "updates": state.updates,
              "directory": str(path), "adapter_sha256": handoff["verified_adapter_sha256"],
              "adapter_tensor_sha256": metrics[-1]["adapter_sha256"], "initialization_id": provenance["initialization_id"],
              "training_cohort_sha256": provenance["cohort_sha256"], "training_order_sha256": provenance["order_sha256"],
              "exposure": state.exposure, "budget": budget, "frozen_parameters_verified": True,
              "adapter_tensors_reloaded_exactly": len(stored), "training_window_seconds": state.wall_seconds,
              "cache_read_seconds": state.cache_read_seconds, "peak_gpu_allocated_bytes": state.peak_gpu_allocated_bytes,
              "peak_gpu_reserved_bytes": state.peak_gpu_reserved_bytes, "gpu": gpu,
              "checkpoint_bytes": sum(p.stat().st_size for p in path.iterdir() if p.is_file())}
    if method == "M2" and epochs == 1:
        if sorted(i for event in metrics for i in event["sample_indices"]) != list(range(budget["examples"])):
            raise ValueError("M2 first pass did not process each sample exactly once")
        if config.get("phase") != "B5":
            result["estimated_gpu_hours_for_30_passes"] = state.wall_seconds * 30 / 3600
    write_json(path.parent / f"validated-{path.name}.json", result)
    print(f"{method} update {state.updates}: budget and Member A reload verified at {path}", flush=True)


def train_method(root, method, uuid, source_commit, resume_step=None):
    from distillation.kd_training import TrainingState

    _, plan, config = snapshot(root)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("CUDA_VISIBLE_DEVICES must select the requested physical UUID")
    gpu = gpu_status(uuid)
    gpu["free_storage_before_bytes"] = shutil.disk_usage(root).free
    windows = json_file(plan / "windows.json")["interleaved"]["windows"]
    settings = config["training"]
    lora = config["lora"]
    folder = root / method
    output = folder
    prefix = []
    if resume_step is not None:
        provenance = json_file(folder / "run.json")
        resume = folder / f"step-{resume_step:06d}"
        prefix = json_lines(folder / "metrics.jsonl")[:resume_step]
        audit_metrics(prefix, windows[:resume_step], method, settings["learning_rate"])
        if not (folder / f"validated-{resume.name}.json").exists():
            state = torch.load(resume / "trainer_state.pt", map_location="cpu", weights_only=True)["state"]
            validate_checkpoint(resume, TrainingState(**state), provenance, config, windows, gpu)
        output = folder / f"resume-{resume_step:06d}"
    options = ["--profile", "pilot", "--b2c-statistics", str(STATISTICS), "--cohort-manifest", str(plan / "cohort.json"),
               "--order-manifest", str(plan / "order.json"), "--initial-adapter", config["initial_adapter"]["path"],
               "--expected-initialization-id", config["initial_adapter"]["tensor_sha256"], "--source-commit", source_commit,
               "--device", "cuda:0", "--output-dir", str(output), "--trace-updates", "--profile-compute",
               "--gradient-checkpointing", "--deterministic", "--target-modules", *lora["target_modules"]]
    for key in ("microbatch_size", "accumulation_steps", "learning_rate", "weight_decay", "gradient_clip", "seed",
                "max_updates", "warmup_updates", "scheduler"):
        options += [f"--{key.replace('_', '-')}", str(settings[key])]
    for flag, key in (("--rank", "rank"), ("--lora-alpha", "alpha"), ("--lora-dropout", "dropout")):
        options += [flag, str(lora[key])]
    for budget in config["scheduled_checkpoints"].values():
        options += ["--save-at-update", str(budget["updates"])]
    options += config["weightings"]["1.0"][method]["cli"]
    if resume_step is not None:
        options += ["--resume", str(resume)]
    args = training_parser().parse_args(options)

    def checkpoint(path, state, provenance):
        validate_checkpoint(path, state, provenance, config, windows, gpu, prefix)

    run(args, checkpoint_validator=checkpoint)
    validated = sorted(folder.glob("validated-step-*.json"))
    metrics_file = folder / "metrics.jsonl"
    if resume_step is not None:
        validated = [*validated, *sorted(output.glob("validated-step-*.json"))]
        metrics_file = folder / "metrics-combined.jsonl"
        with metrics_file.open("x", encoding="utf-8") as stream:
            for entry in [*prefix, *json_lines(output / "metrics.jsonl")]:
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
        resumed = json_file(output / "summary.json")
        resumed["elapsed_seconds"] += sum(event["wall_seconds"] for event in prefix)
        resumed["elapsed_seconds_includes_prefix_setup"] = False
        write_json(folder / "summary.json", resumed)
    result = {"gpu": gpu, "free_storage_after_bytes": shutil.disk_usage(root).free,
              "trainer_flags": options, "metrics_file": str(metrics_file), "checkpoints": [json_file(path) for path in validated]}
    if len(result["checkpoints"]) != 3:
        raise ValueError("A completed method must provide all three validated checkpoints")
    write_json(root / method / "index.json", result)


def schedule(root, uuids, source_commit, methods=METHODS):
    preflight_data, _, _ = snapshot(root)
    # Measured 8K peak plus room for CUDA context and varying allocator queues.
    required_memory = preflight_data["max_reserved_bytes_b4a"] + 2 * 2**30
    if shutil.disk_usage(root).free < preflight_data["estimated_checkpoint_bytes"] + 2**30:
        raise RuntimeError("There is insufficient storage for planned checkpoints and diagnostics")
    if (root / "M2/validated-step-000012.json").is_file():
        observed = json_file(root / "M2/validated-step-000012.json")["peak_gpu_reserved_bytes"]
        required_memory = max(required_memory, observed + 2**30)
    pending = [method for method in methods if not (root / method / "index.json").exists()]
    if any((root / method).exists() for method in pending):
        raise FileExistsError("One pending method already has an incomplete run directory")
    active = {}
    failure = []
    while pending or active:
        for uuid, (process, method, stream) in list(active.items()):
            status = process.poll()
            if status is not None:
                stream.close()
                del active[uuid]
                if status:
                    failure.append(method)
                print(f"{method}: worker exit status {status}", flush=True)
        if failure and not active:
            raise RuntimeError(f"Training requires diagnosis: {', '.join(failure)}")
        for uuid in uuids:
            if failure or not pending or uuid in active:
                continue
            if pending[0] != "M2" and not (root / "M2/validated-step-000012.json").is_file():
                continue
            resource = gpu_status(uuid)
            if resource["free_memory_bytes"] < required_memory or resource["utilization_percent"] > 5:
                continue
            if shutil.disk_usage(root).free < preflight_data["estimated_checkpoint_bytes"]:
                raise RuntimeError("Storage changed during comparative training")
            method = pending.pop(0)
            stream = (root / f"{method}.log").open("xb")
            command = [sys.executable, "-u", "-m", "distillation.b4b_experiment", "train", "--root", str(root),
                       "--method", method, "--gpu-uuid", uuid, "--source-commit", source_commit]
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                       env={**os.environ, "CUDA_VISIBLE_DEVICES": uuid})
            active[uuid] = (process, method, stream)
            print(f"Started {method} on {uuid} with {resource['free_memory_bytes'] / 2**30:.2f} GiB free", flush=True)
        if pending or active:
            time.sleep(25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "train", "schedule"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--resume-step", type=int, choices=(12, 36))
    parser.add_argument("--only", choices=METHODS, action="append")
    parser.add_argument("--gpu-uuid", action="append", default=[])
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    if args.stage == "preflight":
        preflight(args.root)
    elif not args.gpu_uuid or not args.source_commit or len(set(args.gpu_uuid)) != len(args.gpu_uuid):
        parser.error("Training requires unique physical GPU UUIDs and the local source commit")
    elif args.stage == "train":
        if len(args.gpu_uuid) != 1 or not args.method:
            parser.error("A single method requires one GPU UUID")
        train_method(args.root, args.method, args.gpu_uuid[0], args.source_commit, args.resume_step)
    else:
        schedule(args.root, args.gpu_uuid, args.source_commit, args.only or METHODS)


if __name__ == "__main__":
    main()
