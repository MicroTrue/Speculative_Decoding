"""Exact, incrementally readable teacher supervision. Raw scores stay separate from weights."""

import argparse
import json
import os
from pathlib import Path
from shutil import disk_usage
import time
from uuid import uuid4

import numpy as np

from analysis.sensitivity_report import read_run
from data.dataset_manifest import sha256
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, load_sources, run_identity, write_json
from models.prepare_models import MODEL_CONFIG, ROOT

SCHEMA = 1
FORMAT = "per-example memory-mapped NPY, exact float32 teacher log-probabilities"
GIB = 1024 ** 3


def atomic_json(path, value):
    staged = path.with_name(f".{path.name}-{uuid4().hex}")
    write_json(staged, value)
    staged.replace(path)


def cache_spec(identity, sources, examples, reuse=()):
    records = [{"number": i, **example.index()} for i, example in enumerate(examples)]
    return {
        "schema_version": SCHEMA, "representation": FORMAT,
        "score_configuration": identity, "dataset_sources": sources,
        "reuse_sources": list(reuse), "examples": records,
        "code_sha256": {path: sha256(ROOT / path) for path in (
            "distillation/supervision_cache.py", "distillation/supervision_sources.py",
            "analysis/sensitivity_scoring.py", "analysis/measure_sensitivity.py", "models/runtime.py",
        )},
    }


def check_identity(spec, expected_identity, expected_datasets):
    actual = {source["dataset_manifest_sha256"] for source in spec["dataset_sources"]}
    if (spec["schema_version"] != SCHEMA or spec["representation"] != FORMAT
            or spec["score_configuration"] != expected_identity or actual != set(expected_datasets)):
        raise ValueError("Incompatible cache schema, scoring configuration, model revision, or dataset manifest")


def configured_inputs(spec):
    """Resolve the pinned model and verify each dataset manifest in this checkout."""
    identity = spec["score_configuration"]
    pair = json_file(MODEL_CONFIG)
    if (identity["model"] != pair["target"] or identity["tokenizer"] != pair["target"]
            or identity["model_pair_sha256"] != sha256(MODEL_CONFIG)):
        raise ValueError("Cache target/tokenizer revisions differ from the configured model pair")
    return {sha256(ROOT / source["dataset_manifest_path"]) for source in spec["dataset_sources"]}


def shard_path(root, number):
    return root / "shards" / f"{number:06d}"


def read_shard(root, record, vocabulary, verify=True):
    directory = shard_path(root, record["number"])
    try:
        meta = json_file(directory / "complete.json")
        path = directory / "logp.npy"
        if (meta["index"] != record or (verify and sha256(path) != meta["sha256"])
                or path.stat().st_size != meta["bytes"]):
            raise ValueError("Shard index, checksum, or size differs")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.dtype != np.float32 or values.shape != (len(record["positions"]), vocabulary):
            raise ValueError("Unexpected shape or precision")
        return values, meta
    except (OSError, KeyError, TypeError, ValueError, EOFError) as error:
        raise ValueError(f"Incomplete or corrupted supervision shard: {directory}: {error}") from error


def publish_shard(root, record, values, timing):
    if values.dtype != np.float32 or values.ndim != 2 or values.shape[0] != len(record["positions"]):
        raise ValueError("Exact cache shard requires aligned FP32 log-probabilities")
    final = shard_path(root, record["number"])
    stage = final.with_name(f".pending-{final.name}-{uuid4().hex}")
    stage.mkdir()
    path = stage / "logp.npy"
    try:
        started = time.perf_counter()
        with path.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        write_seconds = time.perf_counter() - started
        started = time.perf_counter()
        roundtrip = np.load(path, mmap_mode="r", allow_pickle=False)
        if not np.array_equal(roundtrip, values):
            raise ValueError("Serialized teacher values differ from the input")
        del roundtrip
        read_seconds = time.perf_counter() - started
        meta = {
            "index": record, "sha256": sha256(path), "bytes": path.stat().st_size,
            "serialization_seconds": write_seconds, "warm_reload_verify_seconds": read_seconds, **timing,
        }
        write_json(stage / "complete.json", meta)
        stage.rename(final)
    finally:
        if stage.exists():
            path.unlink(missing_ok=True)
            (stage / "complete.json").unlink(missing_ok=True)
            stage.rmdir()
    return meta


def validate_indices(records):
    ids = set()
    for i, row in enumerate(records):
        sample = row["dataset"], row["sample_id"]
        positions = row["positions"]
        if (sample in ids or row["number"] != i or not positions
                or positions != list(range(row["context_tokens"], row["context_tokens"] + len(positions)))
                or len(positions) != len(row["reference_ids"])
                or len(positions) != len(row["sensitivity"])):
            raise ValueError("Duplicate sample/position or malformed cache index")
        ids.add(sample)


def prepare_cache(root, spec, resume=False):
    validate_indices(spec["examples"])
    if root.exists():
        if not resume:
            raise FileExistsError(f"Select a fresh cache directory or use --resume: {root}")
        if json_file(root / "spec.json") != spec:
            raise ValueError("Resume requires the original model, datasets, row order, and score configuration")
    else:
        root.parent.mkdir(parents=True, exist_ok=True)
        staged = root.with_name(f".initializing-{root.name}-{uuid4().hex}")
        staged.mkdir()
        try:
            write_json(staged / "spec.json", spec)
            staged.rename(root)
        finally:
            if staged.exists():
                (staged / "spec.json").unlink(missing_ok=True)
                staged.rmdir()
    (root / "shards").mkdir(exist_ok=True)


def inspect_shards(root, spec, repair=False):
    vocabulary = spec["score_configuration"]["vocabulary_size"]
    complete, missing = {}, []
    canonical = {f"{record['number']:06d}" for record in spec["examples"]}
    for path in (root / "shards").iterdir():
        if path.name.isnumeric() and path.name not in canonical:
            raise ValueError(f"Unexpected shard {path}")
    for record in spec["examples"]:
        number = record["number"]
        directory = shard_path(root, number)
        if directory.exists():
            try:
                values, meta = read_shard(root, record, vocabulary)
                del values
                complete[number] = meta
                continue
            except ValueError:
                if not repair:
                    raise
                directory.rename(directory.with_name(f".incomplete-{directory.name}-{uuid4().hex}"))
        missing.append(number)
    return complete, missing


def open_cache(root, expected_identity, expected_datasets):
    root = Path(root)
    if not (root / "manifest.json").is_file():
        raise ValueError("Cache has no completion manifest")
    spec = json_file(root / "spec.json")
    manifest = json_file(root / "manifest.json")
    if manifest["spec_sha256"] != sha256(root / "spec.json"):
        raise ValueError("Cache spec checksum differs from the completion manifest")
    if len(manifest["shards"]) != len(spec["examples"]):
        raise ValueError("Cache completion manifest is incomplete")
    check_identity(spec, expected_identity, expected_datasets)
    validate_indices(spec["examples"])
    return spec, manifest


def iter_cache(root, expected_identity, expected_datasets, verify=True):
    """Yield one sample index and one read-only tensor mmap at a time."""
    root = Path(root)
    spec, manifest = open_cache(root, expected_identity, expected_datasets)
    vocabulary = spec["score_configuration"]["vocabulary_size"]
    for record, entry in zip(spec["examples"], manifest["shards"]):
        values, meta = read_shard(root, record, vocabulary, verify)
        if any(entry[key] != meta[key] for key in ("sha256", "bytes")):
            raise ValueError("Shard checksum differs from its completion manifest")
        yield record, values


def reuse_candidates(directories, identity):
    result = {}
    provenance = []
    for path in directories:
        meta, rows = read_run(path)
        if run_identity(meta, identity["window"]) != identity:
            raise ValueError(f"Incompatible B2-A teacher tensor source: {path}")
        provenance.append({"run": path.name, "summary_sha256": sha256(path / "summary.json")})
        for row in rows:
            for condition, filename in row.get("teacher_outputs", {}).items():
                if condition.endswith("-full"):
                    key = meta["dataset_manifest_sha256"], row["sample_id"]
                    entry = (path / filename, meta["artifacts"][filename], row)
                    if key in result:
                        raise ValueError(f"Multiple saved teacher arrays for {key}")
                    result[key] = entry
    return result, provenance


def reuse_prefix(example, candidates, vocabulary):
    row = example.scored
    entry = candidates.get((example.meta["dataset_manifest_sha256"], row["sample_id"]))
    if entry is None:
        return np.empty((0, vocabulary), dtype=np.float32)
    path, meta, scored = entry
    stored = scored.get("teacher_output_positions", scored["prediction_positions"])
    if (sha256(path) != meta["sha256"] or path.stat().st_size != meta["bytes"]
            or scored["prediction_positions"] != row["prediction_positions"]
            or scored["reference_token_ids"] != row["reference_token_ids"]
            or not stored or stored != row["prediction_positions"][:len(stored)]):
        raise ValueError(f"B2-A teacher tensor alignment or integrity differs: {path}")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.dtype != np.float32 or values.shape != (len(stored), vocabulary):
        raise ValueError(f"B2-A teacher tensor format differs: {path}")
    return values


def validate_teacher(values, row):
    """Check B2-A teacher diagnostics independently, including re-scored positions."""
    for start in range(0, len(values), 16):
        part = np.asarray(values[start:start + 16], dtype=np.float64)
        stop = start + len(part)
        ids = np.asarray(row["reference_token_ids"][start:stop])
        probability = np.exp(part)
        if not np.isfinite(part).all():
            raise ValueError("Nonfinite teacher log probabilities")
        np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=0, atol=2e-6)
        np.testing.assert_array_equal(part.argmax(axis=1), row["teacher_argmax"][start:stop])
        np.testing.assert_allclose(probability[np.arange(len(ids)), ids],
                                   row["teacher_reference_probability"][start:stop], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose((-probability * part).sum(axis=1),
                                   row["teacher_entropy"][start:stop], rtol=2e-5, atol=2e-4)


def build(args):
    identity, sources, examples = load_sources(args.run_dir, args.window)
    if args.limit_examples is not None:
        examples = examples[:args.limit_examples]
    candidates, reuse = reuse_candidates([*args.run_dir, *args.reuse_dir], identity)
    spec = cache_spec(identity, sources, examples, reuse)
    root = args.output_dir
    prepare_cache(root, spec, args.resume)
    if (root / "manifest.json").exists():
        # Published caches are immutable, including when corruption is discovered.
        verified = sum(len(values) for _, values in iter_cache(
            root, identity, [source["dataset_manifest_sha256"] for source in sources],
        ))
        print(f"Existing completed cache verified: {verified} positions", flush=True)
        return
    complete, missing = inspect_shards(root, spec, repair=args.resume)
    vocabulary = identity["vocabulary_size"]
    positions = sum(len(examples[i].scored["prediction_positions"]) for i in missing)
    estimate = positions * vocabulary * np.dtype("float32").itemsize
    free = disk_usage(root).free
    reserve = args.reserve_gib * GIB
    print(f"Preflight: {positions} remaining positions, {estimate} FP32 bytes, "
          f"{estimate // 2} FP16 bytes, {free} bytes free", flush=True)
    if free < estimate + reserve:
        raise OSError("Insufficient cache workspace after the requested free-space reserve")
    start = time.perf_counter()
    runtime = None
    for done, number in enumerate(missing, 1):
        example = examples[number]
        saved = reuse_prefix(example, candidates, vocabulary)
        offset = len(saved)
        inference_seconds = 0.0
        if offset < len(example.scored["prediction_positions"]):
            if runtime is None:
                runtime = TeacherRuntime(args, identity)
            values, inference_seconds = runtime.score(example, saved)
        else:
            values = saved
        validate_teacher(values, example.scored)
        complete[number] = publish_shard(root, spec["examples"][number], values, {
            "reused_positions": offset, "scored_positions": len(values) - offset,
            "teacher_seconds": inference_seconds, "teacher_device": args.device,
            "teacher_accelerator": runtime.accelerator if runtime is not None else None,
            "peak_allocated_bytes": runtime.peak() if runtime is not None else None,
        })
        if done % 25 == 0 or done == len(missing):
            print(f"Committed {done}/{len(missing)} new shards", flush=True)
    shards = [{key: complete[number][key] for key in (
        "bytes", "sha256", "serialization_seconds", "warm_reload_verify_seconds",
        "reused_positions", "scored_positions", "teacher_seconds", "teacher_device", "teacher_accelerator",
        "peak_allocated_bytes",
    )} for number in range(len(examples))]
    atomic_json(root / "manifest.json", {
        "spec_sha256": sha256(root / "spec.json"), "shards": shards, "positions": sum(
            len(record["positions"]) for record in spec["examples"]),
        "storage_bytes": sum(item["bytes"] for item in shards),
        "final_build_session_seconds": time.perf_counter() - start,
    })


class TeacherRuntime:
    def __init__(self, args, identity):
        import torch

        from models.prepare_models import prepare_models
        from models.runtime import load_role, runtime_options

        torch.set_num_threads(args.cpu_threads)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device, dtype = runtime_options(args.device, "float32")
        if self.device == "cuda":
            torch.cuda.set_device(args.gpu_index)
            torch.cuda.reset_peak_memory_stats()
        self.accelerator = torch.cuda.get_device_name() if self.device == "cuda" else None
        self.tokenizer, settings = prepare_models(offline=True)
        self.model = load_role(settings, "target", self.device, dtype).requires_grad_(False)
        self.model.set_attn_implementation(identity["attention_backend"])

    def peak(self):
        import torch

        return torch.cuda.max_memory_allocated() if self.device == "cuda" else None

    def score(self, example, saved):
        from analysis.measure_sensitivity import prepared_record
        from analysis.sensitivity_scoring import Prediction, log_probabilities, logits_for

        prediction, _ = prepared_record(self.tokenizer, example.source)
        offset = len(saved)
        tail = Prediction(prediction.prompt + prediction.labels[:offset], prediction.labels[offset:])
        started = time.perf_counter()
        (logits,) = logits_for(self.model, (tail,), self.device)
        values = log_probabilities(logits, saved.shape[1]).cpu().numpy()
        elapsed = time.perf_counter() - started
        return (np.concatenate((saved, values)) if offset else values), elapsed


def validate_run(args):
    root = args.output_dir
    spec = json_file(root / "spec.json")
    identity = spec["score_configuration"]
    datasets = configured_inputs(spec)
    started = time.perf_counter()
    count, size = 0, 0
    for _, values in iter_cache(root, identity, datasets):
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite values in teacher supervision")
        count += len(values)
        size += values.nbytes
    print(json.dumps({"positions": count, "payload_bytes": size,
                      "read_and_integrity_seconds": time.perf_counter() - started}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "validate"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", default=[])
    parser.add_argument("--reuse-dir", type=Path, action="append", default=[])
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--limit-examples", type=int)
    parser.add_argument("--reserve-gib", type=float, default=3.0)
    args = parser.parse_args()
    if args.action == "validate":
        validate_run(args)
    elif (not args.run_dir or not np.isfinite(args.reserve_gib) or args.reserve_gib < 0
          or args.limit_examples is not None and args.limit_examples < 1):
        parser.error("Build requires score sources, a finite nonnegative reserve, and a positive optional limit")
    else:
        build(args)


if __name__ == "__main__":
    main()
