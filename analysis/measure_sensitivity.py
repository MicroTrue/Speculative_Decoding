"""Measure raw B2-A sensitivity on frozen train/validation data."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from itertools import islice
import json
from pathlib import Path
import random
from shutil import disk_usage
import time

import numpy as np
import torch

from analysis.answer_mismatch import answer_logits, comparison
from analysis.retrieval_controls import replacement_controls
from analysis.sensitivity_scoring import (
    NEGATIVE_KL_TOLERANCE, SHORT_KL_TOLERANCE, Prediction, compare_logp, log_probabilities,
    logits_for, teacher_metrics,
)
from data.dataset_manifest import sha256, supervision
from models.prepare_models import MODEL_CONFIG, ROOT, prepare_models
from models.runtime import load_role, runtime_options


def load_rows(directory, split, legacy=False):
    if split not in {"train", "validation"}:
        raise ValueError("B2-A scoring is restricted to training and validation splits")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if legacy:
        if split != "validation":
            raise ValueError("Historical reproduction uses only the validation split")
        filename, expected = "paired-retrieval.jsonl", manifest["jsonl_sha256"]
    else:
        filename, expected = manifest["artifact"]["path"], manifest["artifact"]["sha256"]
        if filename != "examples.jsonl" or manifest["source"]["type"] == "fixture":
            raise ValueError("B2-A requires frozen Phase B1 data")
    path = directory / filename
    if sha256(path) != expected:
        raise ValueError(f"Input data does not match its manifest hash: {path}")
    with path.open(encoding="utf-8") as stream:
        rows = [row for line in stream if line.strip() and (row := json.loads(line))["split"] == split]
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Input split is empty or contains duplicate sample IDs")
    if not legacy and len(rows) != manifest["splits"][split]["examples"]:
        raise ValueError("Input split count differs from the manifest")
    return manifest_path, manifest, rows


def select_rows(rows, groups=None, per_length=None, seed=42):
    if not groups and not per_length:
        return rows
    by_group = defaultdict(list)
    for row in rows:
        by_group[row.get("group_id", row["pair_id"])].append(row)
    group_ids = sorted(by_group)
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    if groups:
        if len(group_ids) < groups:
            raise ValueError("There are fewer eligible groups than requested")
        return [row for group in group_ids[:groups] for row in by_group[group]]
    buckets = defaultdict(list)
    for group in group_ids:
        for row in by_group[group]:
            key = row.get("context_bucket", row["context_tokens"])
            buckets[tuple(key) if isinstance(key, list) else (key,)].append((group, row))
    used = set()
    selected = []
    for bucket, options in sorted(buckets.items(), key=lambda item: len({group for group, _ in item[1]})):
        count = 0
        for group, row in options:
            if group not in used:
                selected.append(row)
                used.add(group)
                count += 1
            if count == per_length:
                break
        if count != per_length:
            raise ValueError(f"Insufficient independent groups for context bucket {bucket}")
    return selected


def prepared_record(tokenizer, row, legacy=False):
    ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
    reference = row["reference_answer"] if legacy else row["reference_response"]
    labels = supervision(tokenizer, row["prompt"], reference, ids)
    start, end = len(ids), len(ids) + len(labels)
    if row["context_tokens"] != start or not legacy and (
            row["supervision_start"], row["supervision_end"], row["response_token_ids"]
    ) != (start, end, labels):
        raise ValueError(f"Supervision boundary or IDs differ from frozen data: {row['sample_id']}")
    prediction = Prediction(tuple(ids), tuple(labels))
    record = {
        "sample_id": row["sample_id"], "dataset": "retrieval" if legacy else row["dataset_name"],
        "split": row["split"], "group_id": row.get("group_id", row["pair_id"]),
        "context_tokens": start, "context_category": row.get(
            "context_bucket", row.get("target_context_tokens", start),
        ), "dependency_distance": row.get("dependency_distance"),
        "target_dependency_distance": row.get("target_dependency_distance"),
        "prediction_positions": list(range(start, end)), "reference_token_ids": labels, "local": {},
    }
    return prediction, record


def batch_iterator(rows, size):
    iterator = iter(rows)
    while batch := list(islice(iterator, size)):
        yield batch


def store_distribution(output, key, values, artifacts):
    filename = f"teacher-{key}.npy"
    np.save(output / filename, values.cpu().numpy(), allow_pickle=False)
    artifacts[key] = filename


def compare_historical_path(model, full, locals_, prediction, windows, device):
    """Compare the same held-out record with the existing single-row FP32 path."""
    prompt = torch.tensor([prediction.prompt], device=device)
    original = answer_logits(model, prompt, prediction.labels)
    full_delta = (log_probabilities(original) - full).abs().max().item()
    if full_delta > 1e-5:
        raise ValueError("Full-context output differs from the historical scorer")
    del full
    delta = 0.0
    for window, policy, values in windows:
        suffix = prompt[:, -window:]
        positions = None
        if policy == "preserved":
            positions = torch.arange(
                prompt.shape[1] - suffix.shape[1], prompt.shape[1] + len(prediction.labels) - 1,
                device=device,
            )[None]
        local = answer_logits(model, suffix, prediction.labels, position_ids=positions)
        baseline = comparison(original, local)
        delta = max(delta, max(abs(a - b) for a, b in zip(baseline["per_token_kl"], locals_[values]["kl"])))
    if delta > 1e-5:
        raise ValueError("Raw KL differs from the historical scorer")
    return {"maximum_full_logp_delta": full_delta, "maximum_kl_delta": delta, "absolute_tolerance": 1e-5}


@torch.inference_mode()
def score_batch(model, tokenizer, rows, args, device, vocabulary, first_index):
    predictions, records = zip(*(prepared_record(tokenizer, row, args.legacy) for row in rows))
    full = tuple(log_probabilities(values, vocabulary) for values in logits_for(model, predictions, device))
    for i, (prediction, record, values) in enumerate(zip(predictions, records, full), start=first_index):
        record.update(teacher_metrics(values, prediction.labels))
        record["all_tokens_correct_teacher_forced"] = all(record["teacher_correct"])
        if i < args.store_examples:
            record["teacher_outputs"] = artifacts = {}
            record["teacher_output_positions"] = record["prediction_positions"][:args.store_positions]
            store_distribution(args.output_dir, f"{i}-full", values[:args.store_positions], artifacts)

    conditions = [(w, p, f"{w}_{p}") for w in args.windows for p in args.position_policies]
    for window, policy, key in conditions:
        inputs = tuple(p.local(window, policy) for p in predictions)
        logits = logits_for(model, inputs, device)
        for i, (prediction, local_input, record, values, alternative) in enumerate(
                zip(predictions, inputs, records, full, logits), start=first_index):
            local = log_probabilities(alternative, vocabulary)
            metrics = compare_logp(values, local, prediction.labels)
            same_prefix = prediction == local_input
            if same_prefix and (max(metrics["kl"]) > SHORT_KL_TOLERANCE
                                or max(metrics["tv"]) > 1e-5):
                raise ValueError(f"Identical full/local inputs disagree: {record['sample_id']}")
            record["local"][key] = {**metrics, "window": window, "position_policy": policy,
                                   "removed_prompt_tokens": len(prediction.prompt) - len(local_input.prompt),
                                   "identical_input": same_prefix,
                                   "complete_prefix_fits": [pos <= window for pos in record["prediction_positions"]]}
            if "teacher_outputs" in record:
                store_distribution(args.output_dir, f"{i}-{key}", local[:args.store_positions],
                                   record["teacher_outputs"])
        del logits, local, alternative

    if args.controls:
        for row, prediction, record, values in zip(rows, predictions, records, full):
            if record["dataset"] != "retrieval":
                raise ValueError("Matched replacements require synthetic retrieval examples")
            edits = replacement_controls(tokenizer, row)
            if tuple(edits["original_input_ids"]) != prediction.prompt:
                raise ValueError("Control tokenization does not match the original prompt")
            record["controls"] = {}
            for name in ("evidence", "irrelevant"):
                edit = edits[name]
                metadata = {k: v for k, v in edit.items() if k != "input_ids"}
                if not args.legacy and metadata != row["replacement_controls"][name]:
                    raise ValueError("Matched replacement differs from the frozen metadata")
                changed = Prediction(tuple(edit["input_ids"]), prediction.labels)
                (logits,) = logits_for(model, (changed,), device)
                record["controls"][name] = {**metadata, **compare_logp(
                    values, log_probabilities(logits, vocabulary), prediction.labels,
                )}
    if args.check_reference:
        for prediction, record, values in zip(predictions, records, full):
            record["historical_reference_check"] = compare_historical_path(
                model, values, record["local"], prediction, conditions, device,
            )
    return records


def run(args):
    if (args.output_dir.exists() or args.batch_size < 1 or args.store_examples < 0 or args.store_positions < 1
            or not args.windows or any(w <= 0 for w in args.windows)
            or len(set(args.windows)) != len(args.windows)
            or len(set(args.position_policies)) != len(args.position_policies)
            or args.check_reference and not args.legacy
            or args.groups is not None and args.groups < 1
            or args.per_length is not None and args.per_length < 1):
        raise ValueError("Invalid scoring options or output directory already exists")
    input_path, manifest, rows = load_rows(args.data_dir, args.split, args.legacy)
    rows = select_rows(rows, args.groups, args.per_length, args.seed)
    if args.controls and not args.legacy and manifest["dataset_name"] != "retrieval":
        raise ValueError("Matched replacement controls require retrieval data")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device, dtype = runtime_options(args.device, "float32")
    if device == "cuda":
        torch.cuda.set_device(args.gpu_index)
        torch.cuda.reset_peak_memory_stats()
    tokenizer, models = prepare_models(offline=True)
    if manifest["tokenizer"]["revision"] != models["target"]["revision"]:
        raise ValueError("Frozen dataset tokenizer revision differs from the configured teacher")
    model = load_role(models, "target", device, dtype).requires_grad_(False)
    model.set_attn_implementation(args.attention_backend)
    vocabulary = model.config.vocab_size
    output_positions = sum(min(len(prepared_record(tokenizer, row, args.legacy)[0].labels), args.store_positions)
                           for row in rows[:args.store_examples])
    tensor_bytes = output_positions * vocabulary * 4 * (1 + len(args.windows) * len(args.position_policies))
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    if tensor_bytes > min(args.max_teacher_mib * 1024 ** 2, disk_usage(args.output_dir.parent).free // 2):
        raise ValueError(f"Pilot tensor storage exceeds the allowed budget ({tensor_bytes} bytes)")
    args.output_dir.mkdir(exist_ok=False)
    source_paths = ("analysis/measure_sensitivity.py", "analysis/sensitivity_scoring.py",
                    "analysis/answer_mismatch.py", "analysis/retrieval_controls.py", "models/runtime.py",
                    "models/prepare_models.py", "data/dataset_manifest.py")
    metadata = {
        "model": models["target"], "model_pair_sha256": sha256(MODEL_CONFIG),
        "tokenizer": manifest["tokenizer"], "dataset_manifest_sha256": sha256(input_path),
        "dataset_payload_sha256": manifest["jsonl_sha256"] if args.legacy else manifest["artifact"]["sha256"],
        "dataset": manifest["dataset"] if args.legacy else manifest["dataset_name"],
        "dataset_version": manifest["dataset"] if args.legacy else manifest["dataset_version"],
        "code_sha256": {item: sha256(ROOT / item) for item in source_paths},
        "versions": {name: version(name) for name in ("torch", "transformers", "tokenizers", "numpy")},
        "window_policy": "fixed_prompt_suffix_plus_identical_preceding_reference_tokens",
        "primary_window": 512, "kl_negative_tolerance": NEGATIVE_KL_TOLERANCE,
        "short_input_tolerance": SHORT_KL_TOLERANCE, "vocabulary_size": vocabulary,
        "teacher_tensor_format": "independent float32 NPY log-probabilities indexed by sample and condition",
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "precision": "float32", "tf32_enabled": False,
        "selected_samples": [row["sample_id"] for row in rows],
    }
    (args.output_dir / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    path = args.output_dir / "rows.jsonl"
    examples, positions = 0, 0
    with path.open("w", encoding="utf-8") as handle:
        for batch in batch_iterator(rows, args.batch_size):
            for record in score_batch(model, tokenizer, batch, args, device, vocabulary, examples):
                handle.write(json.dumps(record, allow_nan=False) + "\n")
                examples += 1
                positions += len(record["prediction_positions"])
            handle.flush()
            if examples % 10 == 0 or examples == len(rows):
                print(f"{examples}/{len(rows)} examples, {positions} positions", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    artifacts = {file.name: {"bytes": file.stat().st_size, "sha256": sha256(file)}
                 for file in sorted(args.output_dir.iterdir()) if file.is_file()}
    summary = {
        **metadata, "examples": examples, "scored_positions": positions,
        "independent_groups": len({row.get("group_id", row["pair_id"]) for row in rows}),
        "elapsed_seconds": elapsed, "positions_per_second": positions / elapsed,
        "gpu_hours": elapsed / 3600 if device == "cuda" else None,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
        "artifacts": artifacts, "storage_bytes": sum(item["bytes"] for item in artifacts.values()),
    }
    done = args.output_dir / "summary.json.tmp"
    done.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    done.rename(args.output_dir / "summary.json")
    print(json.dumps({k: summary[k] for k in ("examples", "scored_positions", "elapsed_seconds",
                                             "peak_allocated_bytes", "storage_bytes")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--legacy", action="store_true", help="Read the historical v3 validation schema")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--groups", type=int, help="Score every example from this many seeded groups")
    sampling.add_argument("--per-length", type=int, help="Select distinct groups per natural context category")
    parser.add_argument("--windows", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--position-policies", choices=("preserved", "reset"), nargs="+", default=["preserved"])
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--check-reference", action="store_true", help="Compare the historical FP32 path on these validation rows")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--attention-backend", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--store-examples", type=int, default=0)
    parser.add_argument("--store-positions", type=int, default=32)
    parser.add_argument("--max-teacher-mib", type=int, default=512)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
