"""Merge B5-A2 shards and audit measured scalar distributions and cache integrity."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
import time

import numpy as np

from analysis.sensitivity_report import SUBSTANTIAL, ZERO, category, read_run
from data.b5a1_integrity import WORKLOADS
from data.dataset_manifest import sha256
from distillation.b5a2_supervision import CACHE_FIELDS, EXPECTED, VOCAB, checked_plan, exclusive, score_metadata, stored
from distillation.supervision_cache import atomic_json, cache_spec, iter_cache, open_cache
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, load_sources, run_identity, write_json
from models.prepare_models import ROOT


def publish_scores(root, plan, buckets):
    output = root / "scores"
    if output.exists():
        for (split, name), parts in buckets.items():
            meta, rows = read_run(output / split / name)
            if any(meta[k] != v for k, v in score_metadata(plan, split, name).items()) or rows != [p["score"] for p in parts]:
                raise ValueError("Previously assembled score run differs from canonical parts")
        return
    with TemporaryDirectory(prefix=".assemble-", dir=root) as temporary:
        stage = Path(temporary) / "scores"
        for (split, name), parts in buckets.items():
            directory = stage / split / name
            directory.mkdir(parents=True)
            rows = directory / "rows.jsonl"
            with rows.open("x", encoding="utf-8", newline="\n") as stream:
                for part in parts:
                    stream.write(json.dumps(part["score"], allow_nan=False) + "\n")
            scores = [p["score"] for p in parts]
            seconds = sum(p["teacher_seconds"] for p in parts)
            positions = sum(len(r["prediction_positions"]) for r in scores)
            meta = {**score_metadata(plan, split, name), "selected_samples": [r["sample_id"] for r in scores],
                    "examples": len(scores), "scored_positions": positions, "independent_groups": len({r["group_id"] for r in scores}),
                    "elapsed_seconds": seconds, "positions_per_second": positions / seconds,
                    "gpu_hours": seconds / 3600, "peak_allocated_bytes": max(p["peak_allocated_bytes"] for p in parts),
                    "peak_reserved_bytes": max(p["peak_reserved_bytes"] for p in parts),
                    "versions": {key: version(key) for key in ("torch", "transformers", "tokenizers", "numpy")},
                    "artifacts": {"rows.jsonl": {"bytes": rows.stat().st_size, "sha256": sha256(rows)}}}
            write_json(directory / "summary.json", meta)
            read_run(directory)
        stage.rename(output)


def summarize(values):
    a = np.asarray(values, dtype=np.float64)
    if not a.size or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Expected finite nonnegative teacher statistics")
    median, p90, p95, p99 = np.percentile(a, (50, 90, 95, 99))
    return {"positions": int(a.size), "mean": float(a.mean()), "median": float(median), "p90": float(p90),
            "p95": float(p95), "p99": float(p99), "zero_fraction": float(np.mean(a == 0)),
            "approximately_zero_fraction": float(np.mean(a <= ZERO)), "at_least_0_1_fraction": float(np.mean(a >= SUBSTANTIAL)),
            "at_least_0_1_count": int(np.count_nonzero(a >= SUBSTANTIAL))}


def strata(rows):
    values, groups = defaultdict(lambda: ([], [])), defaultdict(set)
    for row in rows:
        name = row["dataset"]
        group = name, row["group_id"]
        context = category(row["context_category"])
        tags = ["all", f"workload/{name}", f"context/{name}/{context}", f"source-group/{name}/{group[1]}"]
        if name == "retrieval":
            distance = row["target_dependency_distance"]
            tags += [f"distance/{distance}", f"retrieval-cell/{context}/{distance}"]
        if name == "pg19" and int(context) >= 4096:
            tags.append("natural-long/pg19/4096-plus")
        sensitivity, entropy = row["local"][DEFAULT_WINDOW]["kl"], row["teacher_entropy"]
        if len(sensitivity) != len(entropy) or len(entropy) != len(row["prediction_positions"]):
            raise ValueError("Scalar distributions do not cover all expected positions")
        for tag in tags:
            values[tag][0].extend(sensitivity)
            values[tag][1].extend(entropy)
            groups[tag].add(group)
    return {tag: {"groups": len(groups[tag]), "raw_sensitivity": summarize(s), "teacher_entropy": summarize(e)}
            for tag, (s, e) in sorted(values.items())}


def historical_distributions():
    old = {split: [] for split in EXPECTED}
    for name in WORKLOADS:
        for split, path in (("train", ROOT / "results/raw/b2a" / f"{name}-pilot"),
                            ("validation", ROOT / "results/raw/b4a-sensitivity" / name)):
            meta, rows = read_run(path)
            if meta["configuration"]["split"] != split or meta["precision"] != "float32" or meta["tf32_enabled"]:
                raise ValueError("Historical reference has different evaluation semantics")
            if split == "train":
                frozen = json_file(ROOT / "configs/b4/full-pilot/cohort.json")["rows"]
            else:
                index = json_file(ROOT / "data/processed/b4a-validation-final/validation.json")
                frozen = [{**row, "dataset": name} for row in index["datasets"][name]["rows"]]
            if {r["sample_id"] for r in rows} != {r["sample_id"] for r in frozen if r["dataset"] == name}:
                raise ValueError("Historical score rows differ from the B4 frozen cohorts")
            old[split].extend(rows)
    return {split: strata(rows) for split, rows in old.items()}


def merge(root):
    with exclusive(root / "workers/assemble.lock"):
        started = time.perf_counter()
        plan, rows = checked_plan(root)
        theoretical = EXPECTED["train"][2] * VOCAB * 4 + EXPECTED["train"][0] * 128
        cache = root / "cache"
        actual_shards = {p.name for p in (cache / "shards").iterdir() if p.name.isnumeric()}
        actual_scalars = {p.name for p in (root / "validation-parts").glob("*.json") if not p.name.startswith(".")}
        if (actual_shards != {f"{i:06d}" for i in range(EXPECTED["train"][0])}
                or actual_scalars != {f"{t['id']:06d}.json" for t in plan["tasks"] if t["split"] == "validation"}):
            raise ValueError("Worker output is incomplete or contains unexpected shards")
        buckets, shards = defaultdict(list), []
        all_by_split = defaultdict(list)
        for task, row in zip(plan["tasks"], rows):
            meta = stored(root, plan, task, row)
            if meta is None:
                raise ValueError(f"Missing sample {task['sample']}")
            buckets[task["split"], task["dataset"]].append(meta)
            all_by_split[task["split"]].append(meta["score"])
            if task["split"] == "train":
                shards.append(meta)
        verify_seconds = time.perf_counter() - started
        publish_scores(root, plan, buckets)
        score_root = root / "scores"
        identity, sources, examples = load_sources([score_root / "train" / name for name in WORKLOADS])
        for name in WORKLOADS:
            meta, _ = read_run(score_root / "validation" / name)
            if run_identity(meta, DEFAULT_WINDOW) != identity:
                raise ValueError("Training and validation differ in score configuration")
        spec = cache_spec(identity, sources, examples)
        spec["code_sha256"]["distillation/b5a2_supervision.py"] = sha256(ROOT / "distillation/b5a2_supervision.py")
        if spec["examples"] != [r["index"] for r in shards] or sum(r["bytes"] for r in shards) != theoretical:
            raise ValueError("Cache index, exact size or canonical ordering differs")
        if (cache / "spec.json").exists():
            if json_file(cache / "spec.json") != spec:
                raise ValueError("Previously assembled cache spec differs")
        else:
            atomic_json(cache / "spec.json", spec)
        worker_runs = [json_file(p) for p in sorted((root / "workers").glob("[0-9]*.json"))]
        pilot = json_file(root / "pilot.json")
        measured = {"schema_version": 1, "spec_sha256": sha256(cache / "spec.json"),
                    "shards": [{k: item[k] for k in CACHE_FIELDS} for item in shards],
                    "positions": EXPECTED["train"][2], "storage_bytes": theoretical,
                    "final_build_session_seconds": sum(p["elapsed_seconds"] for p in worker_runs)}
        if (cache / "manifest.json").exists():
            if json_file(cache / "manifest.json") != measured:
                raise ValueError("Previously assembled cache manifest differs")
        else:
            atomic_json(cache / "manifest.json", measured)
        open_cache(cache, identity, [s["dataset_manifest_sha256"] for s in sources])
        periods = {}
        for split in EXPECTED:
            parts = [part for (kind, _), items in buckets.items() if kind == split for part in items]
            examples_count, group_count, positions = EXPECTED[split]
            full = sum(p["full_seconds"] for p in parts)
            score = sum(p["teacher_seconds"] for p in parts)
            periods[split] = {"examples": examples_count, "groups": group_count, "positions": positions,
                              "full_seconds": full, "local_and_reductions_seconds": score - full,
                              "combined_scoring_seconds": score, "positions_per_scoring_second": positions / score,
                              "peak_allocated_bytes": max(p["peak_allocated_bytes"] for p in parts),
                              "peak_reserved_bytes": max(p["peak_reserved_bytes"] for p in parts),
                              "scalar_score_bytes": sum((score_root / split / name / "rows.jsonl").stat().st_size for name in WORKLOADS)}
        serialization = sum(r["serialization_seconds"] for r in shards)
        raw_summary = {"B4": historical_distributions(), "B5": {split: strata(items) for split, items in all_by_split.items()},
                       "existing_descriptive_raw_kl_cutoff": SUBSTANTIAL, "existing_numerical_zero_tolerance": ZERO}
        atomic_json(root / "distributions.json", raw_summary)
        info = {"cache_positions": EXPECTED["train"][2], "cache_shards": len(shards), "cache_npy_bytes": theoretical,
                "cache_tensor_bytes": theoretical - len(shards) * 128, "cache_manifest_sha256": sha256(cache / "manifest.json"),
                "cache_spec_sha256": measured["spec_sha256"], "validation_dense_shards": 0, "plan_sha256": sha256(root / "plan.json"),
                "verification_seconds": verify_seconds, "worker_runs": worker_runs, "pilot_seconds": pilot["elapsed_seconds"],
                "summed_worker_hours_including_io": measured["final_build_session_seconds"] / 3600,
                "gpu_hours_including_pilot_and_io": (measured["final_build_session_seconds"] + pilot["elapsed_seconds"]) / 3600,
                "serialization_seconds": serialization, "serialization_mib_per_second": theoretical / (1024**2 * serialization),
                "roundtrip_mmap_seconds": sum(r["warm_reload_verify_seconds"] for r in shards),
                "storage_free_bytes_after_assembly": disk_usage(root).free, "scoring": periods,
                "score_artifacts": {f"{s}/{n}": sha256(score_root / s / n / "summary.json") for s in EXPECTED for n in WORKLOADS},
                "pending_files": sum(p.name.startswith(".pending-") for p in (cache / "shards").iterdir())}
        atomic_json(root / "audit.json", info)
        print(json.dumps({k: v for k, v in info.items() if k in ("cache_positions", "cache_npy_bytes", "scoring", "gpu_hours_including_pilot_and_io")}), flush=True)


def validate(root):
    cache = root / "cache"
    spec = json_file(cache / "spec.json")
    audit = json_file(root / "audit.json")
    _, rows = checked_plan(root)
    expected = [r for r in rows if r["split"] == "train"]
    start = time.perf_counter()
    positions, size, samples = 0, 0, 0
    for (record, values), row in zip(iter_cache(cache, spec["score_configuration"],
                                               [s["dataset_manifest_sha256"] for s in spec["dataset_sources"]]), expected, strict=True):
        if record["sample_id"] != row["sample_id"] or record["reference_ids"] != row["response_token_ids"]:
            raise ValueError("Final mmap cache does not follow the frozen reference sequence")
        if not np.isfinite(values).all():
            raise ValueError("Final mmap cache contains nonfinite log-probabilities")
        positions += len(values)
        size += values.nbytes
        samples += 1
    if (samples, positions, size) != (audit["cache_shards"], audit["cache_positions"], audit["cache_tensor_bytes"]):
        raise ValueError("Independent cache reopen did not read the exact frozen exposure")
    result = {"examples": samples, "positions": positions, "payload_bytes": size,
              "read_and_integrity_seconds": time.perf_counter() - start, "manifest_sha256": sha256(cache / "manifest.json")}
    atomic_json(root / "validation.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("merge", "validate"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    {"merge": merge, "validate": validate}[args.action](args.root)


if __name__ == "__main__":
    main()
