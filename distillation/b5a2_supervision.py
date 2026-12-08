"""Score frozen B5 supervision once and publish B2-compatible outputs."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
from shutil import disk_usage
import time
from types import SimpleNamespace

import numpy as np
import torch

from analysis.measure_sensitivity import load_rows, prepared_record
from analysis.sensitivity_report import read_run
from analysis.sensitivity_scoring import compare_logp, log_probabilities, logits_for, teacher_metrics
from data.b5a1_integrity import WORKLOADS, row_hashes
from data.dataset_manifest import read_split, sha256
from distillation.supervision_cache import (
    TeacherRuntime, atomic_json, publish_shard, read_shard, shard_path, validate_teacher,
)
from distillation.supervision_sources import DEFAULT_WINDOW, ScoredExample, json_file, run_identity, validate_alignment
from models.prepare_models import MODEL_CONFIG, ROOT, prepare_models


VOCAB = 151936
WINDOW = 512
FROZEN = Path("data/processed/b5a1")
EXPECTED = {"train": (1080, 226, 49987), "validation": (521, 140, 57373)}
INDEX_HASH = {"train": "b9a220ae03e800ad72e9677faa6ab0f76e1165192bd4fc5d13122f3eb8b20b46",
              "validation": "db30efd7829d8d31704861d4b2dce137ba2b03459cd080f195031715720adf48"}
CACHE_FIELDS = ("bytes", "sha256", "serialization_seconds", "warm_reload_verify_seconds", "reused_positions",
                "scored_positions", "teacher_seconds", "teacher_device", "teacher_accelerator", "peak_allocated_bytes")


def frozen_inputs():
    pair = json_file(MODEL_CONFIG)
    audit = json_file(FROZEN / "audit.json")
    if audit["reserved_test_payload_rows_decoded"] or any(
            r["selected_exact_duplicates"] or r["selected_source_group_leakage"] or r["b4_validation_prompt_matches_in_train"]
            for r in audit["datasets"].values()):
        raise ValueError("B5-A1 source isolation audit failed")
    inputs, tasks, rows = {}, [], []
    train_index = 0
    for split, expected in EXPECTED.items():
        index = FROZEN / f"{split}.json"
        frozen = json_file(index)
        if (sha256(index) != INDEX_HASH[split] or frozen["models"] != pair
                or frozen["model_pair_config_sha256"] != sha256(MODEL_CONFIG) or frozen["split"] != split):
            raise ValueError(f"Frozen B5-A1 index or model revision differs: {split}")
        count = groups = positions = 0
        for name in WORKLOADS:
            data_dir = FROZEN / split / name
            path, manifest, source = load_rows(data_dir, split)
            expected_data = frozen["datasets"][name]
            payload = data_dir / manifest["artifact"]["path"]
            if (path != FROZEN / expected_data["manifest"] or sha256(path) != expected_data["manifest_sha256"]
                    or sha256(payload) != expected_data["payload_sha256"] or manifest["dataset_name"] != name
                    or manifest["tokenizer"] != frozen["tokenizer"]):
                raise ValueError(f"Frozen payload or tokenizer differs: {data_dir}")
            inputs[f"{split}/{name}"] = {"data_dir": data_dir.as_posix(), "manifest_sha256": sha256(path),
                                         "payload_sha256": manifest["artifact"]["sha256"], "tokenizer": manifest["tokenizer"],
                                         "dataset_version": manifest["dataset_version"]}
            count += len(source)
            groups += len({r["group_id"] for r in source})
            positions += sum(r["response_tokens"] for r in source)
            for r in source:
                if (row_hashes(r) != (r["prompt_sha256"], r["payload_sha256"])
                        or r["input_tokens"] > manifest["max_sequence_tokens"]
                        or r["input_tokens"] != r["context_tokens"] + r["response_tokens"]
                        or (r["supervision_start"], r["supervision_end"]) != (r["context_tokens"], r["input_tokens"])):
                    raise ValueError(f"Frozen example boundary or fingerprint differs: {r['sample_id']}")
                tasks.append({"id": len(tasks), "split": split, "dataset": name, "sample": r["sample_id"],
                              "positions": r["response_tokens"], "input_tokens": r["input_tokens"],
                              "cache_number": train_index if split == "train" else None})
                rows.append(r)
                train_index += int(split == "train")
        if (count, groups, positions) != expected:
            raise ValueError(f"Frozen B5 budget differs: {split}")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate frozen B5 sample")
    for key in ("group_id", "prompt_sha256", "payload_sha256"):
        train = {(r["dataset_name"], r[key]) for r in rows if r["split"] == "train"}
        if train & {(r["dataset_name"], r[key]) for r in rows if r["split"] == "validation"}:
            raise ValueError(f"Frozen train and validation intersect by {key}")
    return pair, inputs, tasks, rows


def partition(tasks, workers):
    """Deterministic longest-work-first partition, separate within each workload and split."""
    assigned = [[] for _ in range(workers)]
    sections = defaultdict(list)
    for task in tasks:
        sections[task["split"], task["dataset"]].append(task)
    for section in sections.values():
        loads = [0] * workers
        def cost(task):
            n = task["input_tokens"]
            return n * 10000 + n * n + task["positions"] * 18000
        for task in sorted(section, key=lambda t: (-cost(t), t["id"])):
            owner = min(range(workers), key=lambda i: (loads[i], i))
            assigned[owner].append(task["id"])
            loads[owner] += cost(task)
    return [sorted(ids) for ids in assigned]


def checked_plan(root):
    pair, inputs, tasks, rows = frozen_inputs()
    plan = json_file(root / "plan.json")
    actual = {"models": pair, "inputs": inputs, "tasks": tasks, "partitions": partition(tasks, len(plan["partitions"]))}
    if plan != actual:
        raise ValueError("The frozen inputs or worker assignment differ from the original plan")
    return plan, rows


def initialize(root, workers):
    pair, inputs, tasks, rows = frozen_inputs()
    tokenizer, _ = prepare_models(offline=True)
    for row in rows:
        prepared_record(tokenizer, row)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        raise FileExistsError("A B5-A2 plan already exists. Resume against that plan.")
    required = EXPECTED["train"][2] * VOCAB * 4 + EXPECTED["train"][0] * 128
    if disk_usage(root).free < required + 3 * 1024**3:
        raise OSError("Training cache would leave less than 3 GiB free")
    for directory in ("cache/shards", "validation-parts", "workers"):
        (root / directory).mkdir(parents=True)
    atomic_json(root / "plan.json", {"models": pair, "inputs": inputs, "tasks": tasks, "partitions": partition(tasks, workers)})
    print(f"Verified exact causal coordinates for {len(rows)} frozen training and validation examples", flush=True)


def score_metadata(plan, split, name):
    source = plan["inputs"][f"{split}/{name}"]
    return {"model": plan["models"]["target"], "model_pair_sha256": sha256(MODEL_CONFIG), "tokenizer": source["tokenizer"],
            "dataset_manifest_sha256": source["manifest_sha256"], "dataset_payload_sha256": source["payload_sha256"],
            "dataset": name, "dataset_version": source["dataset_version"], "precision": "float32", "tf32_enabled": False,
            "window_policy": "fixed_prompt_suffix_plus_identical_preceding_reference_tokens", "primary_window": WINDOW,
            "vocabulary_size": VOCAB, "configuration": {"data_dir": source["data_dir"], "split": split, "batch_size": 1,
                                                        "attention_backend": "sdpa", "windows": [WINDOW], "position_policies": ["preserved"]}}


def runtime_for(plan):
    meta = score_metadata(plan, "train", "retrieval")
    runtime = TeacherRuntime(SimpleNamespace(cpu_threads=2, device="cuda", gpu_index=0), run_identity(meta, DEFAULT_WINDOW))
    if runtime.model.config.vocab_size != VOCAB or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Teacher precision or vocabulary pin failed")
    return runtime


@torch.inference_mode()
def score_example(runtime, source, retain):
    prediction, row = prepared_record(runtime.tokenizer, source)
    started = time.perf_counter()
    (logits,) = logits_for(runtime.model, (prediction,), runtime.device)
    full = log_probabilities(logits, VOCAB)
    del logits
    row.update(teacher_metrics(full, prediction.labels))
    row["all_tokens_correct_teacher_forced"] = all(row["teacher_correct"])
    full_seconds = time.perf_counter() - started
    view = prediction.local(WINDOW, "preserved")
    if view == prediction:
        local = full
    else:
        (logits,) = logits_for(runtime.model, (view,), runtime.device)
        local = log_probabilities(logits, VOCAB)
        del logits
    result = compare_logp(full, local, prediction.labels)
    row["local"][DEFAULT_WINDOW] = {**result, "window": WINDOW, "position_policy": "preserved",
                                   "removed_prompt_tokens": len(prediction.prompt) - len(view.prompt),
                                   "identical_input": view == prediction,
                                   "complete_prefix_fits": [p <= WINDOW for p in row["prediction_positions"]]}
    if view == prediction and (max(result["kl"]) > 1e-6 or max(result["tv"]) > 1e-5):
        raise ValueError("Identical full/local input differs")
    validate_alignment(source, row, DEFAULT_WINDOW, VOCAB)
    values = full.cpu().numpy() if retain else None
    torch.cuda.synchronize()
    return row, values, full_seconds, time.perf_counter() - started


def cache_record(source, row, metadata, index):
    return {"number": index, **ScoredExample(source, row, Path(), metadata, DEFAULT_WINDOW).index()}


def scalar_path(root, task):
    return root / "validation-parts" / f"{task['id']:06d}.json"


def stored(root, plan, task, source):
    if task["split"] == "train":
        directory = shard_path(root / "cache", task["cache_number"])
        if not directory.exists():
            return None
        meta = json_file(directory / "complete.json")
        row = meta["score"]
        expected = cache_record(source, row, score_metadata(plan, "train", task["dataset"]), task["cache_number"])
        values, _ = read_shard(root / "cache", expected, VOCAB)
        del values
    else:
        path = scalar_path(root, task)
        if not path.exists():
            return None
        meta = json_file(path)
        row = meta["score"]
        if meta["task"] != task:
            raise ValueError("Validation scalar does not match its unique task")
    validate_alignment(source, row, DEFAULT_WINDOW, VOCAB)
    return meta


def score_task(root, plan, runtime, task, source, physical_uuid, gate=False):
    existing = stored(root, plan, task, source)
    if existing is not None:
        return existing, False
    train = task["split"] == "train"
    row, values, full, total = score_example(runtime, source, train)
    timing = {"score": row, "scored_positions": task["positions"], "reused_positions": 0,
              "teacher_seconds": total, "full_seconds": full, "teacher_device": runtime.device,
              "teacher_accelerator": runtime.accelerator, "physical_uuid": physical_uuid,
              "peak_allocated_bytes": runtime.peak(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    if train:
        if gate:
            validate_teacher(values, row)
        record = cache_record(source, row, score_metadata(plan, "train", task["dataset"]), task["cache_number"])
        return publish_shard(root / "cache", record, values, timing), True
    path = scalar_path(root, task)
    atomic_json(path, {"task": task, **timing})
    return timing, True


def historical_training_row(manifest_path, manifest_sha, sample):
    manifest = json_file(manifest_path)
    payload = manifest_path.parent / manifest["artifact"]["path"]
    if sha256(manifest_path) != manifest_sha or sha256(payload) != manifest["artifact"]["sha256"]:
        raise ValueError("The historical B2 training source differs from the cached provenance")
    for row in read_split(payload, "train"):
        if row["sample_id"] == sample:
            return row
    raise ValueError(f"Missing historical training sample: {sample}")


def historical_checks(runtime):
    result = {}
    previous = ROOT / "results/raw/b2b/cache-pilot"
    prior_spec = json_file(previous / "spec.json")
    b4 = ROOT / "data/processed/b4a-validation-final"
    for name in WORKLOADS:
        _, _, held = load_rows(b4 / name, "validation")
        source = max(held, key=lambda r: r["context_tokens"])
        _, historical = read_run(ROOT / "results/raw/b4a-sensitivity" / name)
        old = next(r for r in historical if r["sample_id"] == source["sample_id"])
        fresh, _, _, _ = score_example(runtime, source, False)
        validate_alignment(source, old, DEFAULT_WINDOW, VOCAB)
        errors = {key: float(np.max(np.abs(np.asarray(fresh[key]) - old[key])))
                  for key in ("teacher_entropy", "teacher_reference_probability")}
        errors["raw_kl"] = float(np.max(np.abs(np.asarray(fresh["local"][DEFAULT_WINDOW]["kl"]) - old["local"][DEFAULT_WINDOW]["kl"])))
        if fresh["teacher_argmax"] != old["teacher_argmax"] or max(errors.values()) > 2e-5:
            raise ValueError(f"B4 historical teacher statistics differ: {name} {errors}")
        reference = next(r for r in prior_spec["examples"] if r["dataset"] == name)
        old_source = next(s for s in prior_spec["dataset_sources"] if s["dataset"] == name)
        original = historical_training_row(ROOT / old_source["dataset_manifest_path"], old_source["dataset_manifest_sha256"],
                                           reference["sample_id"])
        row, values, _, _ = score_example(runtime, original, True)
        old_values, _ = read_shard(previous, reference, VOCAB)
        error = float(np.max(np.abs(old_values - values)))
        if row["prediction_positions"] != reference["positions"] or error > 2e-5:
            raise ValueError(f"B2 historical teacher cache differs: {name} {error}")
        result[name] = {"b4_sample": source["sample_id"], "b4_positions": len(old["prediction_positions"]),
                        "b4_max_absolute_deltas": errors, "b2_sample": original["sample_id"],
                        "b2_positions": len(values), "b2_max_logp_delta": error}
    return result


@contextmanager
def exclusive(path):
    from fcntl import LOCK_EX, LOCK_NB, flock
    with path.open("a") as handle:
        flock(handle, LOCK_EX | LOCK_NB)
        yield


def pilot(root, physical_uuid):
    with exclusive(root / "workers/pilot.lock"):
        if (root / "pilot.json").exists():
            raise FileExistsError("Representative pilot already passed")
        plan, rows = checked_plan(root)
        started = time.perf_counter()
        runtime = runtime_for(plan)
        historic = historical_checks(runtime)
        chosen = {}
        for task in plan["tasks"]:
            key = task["split"], task["dataset"]
            prior = chosen.get(key)
            if prior is None or (task["input_tokens"], task["positions"]) > (prior["input_tokens"], prior["positions"]):
                chosen[key] = task
        records = []
        for task in chosen.values():
            meta, fresh = score_task(root, plan, runtime, task, rows[task["id"]], physical_uuid, gate=True)
            records.append({"task": task, "new": fresh, **{key: meta[key] for key in meta if key not in {"task", "score", "index"}}})
        atomic_json(root / "pilot.json", {"status": "passed", "uuid": physical_uuid, "historical": historic,
                                          "workloads": records, "elapsed_seconds": time.perf_counter() - started,
                                          "peak_allocated_bytes": runtime.peak(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        print("Representative training/validation pilot and B2/B4 comparisons passed", flush=True)


def worker(root, index, physical_uuid):
    with exclusive(root / "workers" / f"{index}.lock"):
        if json_file(root / "pilot.json")["status"] != "passed":
            raise ValueError("The representative GPU gate must pass first")
        plan, rows = checked_plan(root)
        ids = plan["partitions"][index]
        started = time.perf_counter()
        runtime = None
        computed = reused = positions = 0
        for number, task_id in enumerate(ids, 1):
            task, row = plan["tasks"][task_id], rows[task_id]
            existing = stored(root, plan, task, row)
            if existing is None:
                if runtime is None:
                    runtime = runtime_for(plan)
                score_task(root, plan, runtime, task, row, physical_uuid)
                computed += 1
            else:
                reused += 1
            positions += task["positions"]
            if number % 25 == 0 or number == len(ids):
                print(f"worker {index}: {number}/{len(ids)} examples; {positions} positions", flush=True)
        event = {"worker": index, "physical_uuid": physical_uuid, "examples": len(ids), "positions": positions,
                 "computed": computed, "reused": reused, "elapsed_seconds": time.perf_counter() - started,
                 "peak_allocated_bytes": runtime.peak() if runtime else 0,
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved() if runtime else 0}
        atomic_json(root / "workers" / f"{index}-{time.time_ns()}.json", event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "pilot", "worker"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.action == "init":
        if args.workers < 1:
            parser.error("At least one worker is required")
        initialize(args.root, args.workers)
    else:
        import os
        physical_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not physical_uuid.startswith("GPU-") or "," in physical_uuid or torch.cuda.device_count() != 1:
            parser.error("Pin exactly one CUDA device by physical GPU UUID")
        if args.action == "pilot":
            pilot(args.root, physical_uuid)
        elif args.index is None or args.index < 0:
            parser.error("Worker index must be nonnegative")
        else:
            worker(args.root, args.index, physical_uuid)


if __name__ == "__main__":
    main()
