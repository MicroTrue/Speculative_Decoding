"""Estimate B5-A2 storage and compute from B2 and B4 measurements."""

import argparse
from collections import Counter
import csv
from itertools import combinations
import math
from pathlib import Path
import shutil

import numpy as np

from data.b5a1_integrity import WORKLOADS, json_file, write_json
from data.dataset_manifest import read_split
from models.prepare_models import ROOT


def row_shape(context, response):
    actual = context + response - 1
    return np.array([1, actual / 1000, actual * (actual + 1) / 2e6, response / 1000])


def fit_nonnegative(x, y):
    """Least-squares fit over nonnegative coefficient subsets of the small design."""
    best, loss = None, float("inf")
    for count in range(1, x.shape[1] + 1):
        for indices in combinations(range(x.shape[1]), count):
            weights, *_ = np.linalg.lstsq(x[:, indices], y, rcond=None)
            if (weights < 0).any():
                continue
            error = float(np.mean((x[:, indices] @ weights - y) ** 2))
            if error < loss:
                best, loss = np.zeros(x.shape[1]), error
                best[list(indices)] = weights
    if best is None:
        raise ValueError("No nonnegative timing fit")
    return best, math.sqrt(loss)


def shape(rows, local=False):
    return np.sum([row_shape(min(r["context_tokens"], 512) if local else r["context_tokens"], r["response_tokens"])
                   for r in rows if not local or r["context_tokens"] > 512], axis=0) if any(
                       not local or r["context_tokens"] > 512 for r in rows) else np.zeros(4)


def workload(features):
    return {"forwards": round(features[0]), "causal_input_tokens": round(features[1] * 1000),
            "causal_attention_pairs": round(features[2] * 1000000), "projected_supervised_positions": round(features[3] * 1000)}


def timing_sources():
    cache = ROOT / "results/raw/b2b/cache-pilot"
    spec = json_file(cache / "spec.json")
    manifest = json_file(cache / "manifest.json")
    vocabulary = spec["score_configuration"]["vocabulary_size"]
    headers = {entry["bytes"] - len(record["positions"]) * 4 * vocabulary
               for record, entry in zip(spec["examples"], manifest["shards"])}
    if headers != {128} or manifest["positions"] != 7443 or len(spec["examples"]) != len(manifest["shards"]):
        raise ValueError("B2-B FP32 .npy cache format differs from the exact byte model")
    teacher_x = np.array([row_shape(r["context_tokens"], len(r["positions"])) for r in spec["examples"]])
    teacher_y = np.array([e["teacher_seconds"] for e in manifest["shards"]])
    teacher_coefficients, teacher_rms = fit_nonnegative(teacher_x, teacher_y)

    plan = ROOT / "configs/b4/full-pilot"
    windows = json_file(plan / "windows.json")["interleaved"]["windows"]
    basis = json_file(plan / "cohort.json")["rows"]
    shapes = np.array([row_shape(r["context_tokens"], len(r["positions"])) for r in basis])
    window_features = {r["update"]: np.r_[1, shapes[r["indices"]].sum(axis=0)] for r in windows}
    with (ROOT / "results/summaries/b4b-training-curves.csv").open(encoding="utf-8", newline="") as stream:
        curves = list(csv.DictReader(stream))
    training_x = np.array([window_features[int(r["update"])] for r in curves])
    training_y = np.array([float(r["wall_seconds"]) for r in curves])
    training_coefficients, training_rms = fit_nonnegative(training_x, training_y)
    return vocabulary, teacher_coefficients, teacher_rms, training_coefficients, training_rms, float(teacher_y.sum()), float(training_y.sum())


def estimate(args):
    vocabulary, teacher, teacher_rms, student, student_rms, teacher_measured, training_measured = timing_sources()
    out = {"basis": "estimates only; no B5 models executed", "vocabulary": vocabulary, "fp32_bytes_per_value": 4,
           "npy_header_bytes_per_shard": 128, "storage_free_bytes": {"server_storage": args.server_free_bytes,
                                                                      "server_workspace": args.workspace_free_bytes,
                                                                      "local_workspace": shutil.disk_usage(ROOT).free},
           "calibration": {"b2b_full_teacher_seconds": teacher_measured, "b4b_training_measured_window_seconds": training_measured,
                           "teacher_coefficients": teacher.tolist(), "teacher_fit_rmse_seconds_per_example": teacher_rms,
                           "student_coefficients": student.tolist(), "student_fit_rmse_seconds_per_window": student_rms,
                           "features": ["examples", "causal input tokens / 1000", "causal attention pairs / 1000000", "supervised positions / 1000"],
                           "student_extra_feature": "optimizer windows (first coefficient)", "batch_reference": "B2-B and B4-A batch 1",
                           "training_assumption": "B4-B microbatch 1, at most 10 examples per optimizer window"}}
    for split in ("train", "validation"):
        sections, aggregate, features = {}, Counter(), np.zeros(4)
        for name in WORKLOADS:
            rows = list(read_split(args.cohort / split / name / "examples.jsonl", split))
            full, local = shape(rows), shape(rows, local=True)
            features += full
            data = workload(full)
            raw_bytes = data["projected_supervised_positions"] * vocabulary * 4
            disk_bytes = raw_bytes + data["forwards"] * 128
            b4 = ROOT / "data/processed/b4a-validation-final" / name / "examples.jsonl"
            baseline = list(read_split(b4, "validation"))
            measured = json_file(ROOT / "results/raw/b4a-sensitivity" / name / "summary.json")["elapsed_seconds"]
            # The B4-A 512-preserved run times the full/local passes and reductions together.
            ratio = float((full + local) @ teacher / ((shape(baseline) + shape(baseline, local=True)) @ teacher))
            scalar = {"processed_input_tokens": data["causal_input_tokens"] + len(rows), "fp32_tensor_bytes": raw_bytes,
                      "fp32_npy_bytes": disk_bytes, "fp32_full_teacher_seconds": float(full @ teacher),
                      "fp32_local_only_forward_seconds": float(local @ teacher), "sensitivity_512_full_and_local_seconds": measured * ratio}
            aggregate.update(scalar)
            sections[name] = {**scalar, "full": data, "local_512_additional": workload(local), "b4a_512_measured_seconds": measured}
        aggregate["supervised_positions"] = round(features[3] * 1000)
        aggregate["examples"] = round(features[0])
        out[split] = {"workloads": sections, "totals": dict(aggregate)}
        if split == "train":
            windows_count = math.ceil(features[0] / 10)
            pass_seconds = float(np.r_[windows_count, features] @ student)
            out[split]["student_optimization_gpu_hours"] = {n: n * pass_seconds / 3600 for n in (1, 2, 3)}
    train_bytes = out["train"]["totals"]["fp32_npy_bytes"]
    out["remaining_server_storage_after_training_npy_bytes"] = args.server_free_bytes - train_bytes
    write_json(args.output, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-free-bytes", type=int, required=True)
    parser.add_argument("--workspace-free-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    estimate(args)


if __name__ == "__main__":
    main()
