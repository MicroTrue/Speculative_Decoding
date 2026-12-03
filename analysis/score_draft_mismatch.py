"""Compare the frozen draft against aligned exact teacher cache rows."""

import argparse
import json
from pathlib import Path
import time

import torch

from analysis.measure_sensitivity import prepared_record
from analysis.sensitivity_scoring import compare_logp, log_probabilities, logits_for
from data.dataset_manifest import sha256
from distillation.supervision_cache import atomic_json, iter_cache
from distillation.supervision_sources import DEFAULT_WINDOW, load_sources
from models.prepare_models import ROOT, prepare_models
from models.runtime import load_role, runtime_options


def mismatch(full, draft, labels):
    compared = compare_logp(full, draft, labels)
    teacher_top = full.argmax(dim=-1, keepdim=True)
    return {
        "draft_kl": compared["kl"], "draft_tv": compared["tv"],
        "draft_top1_agreement": compared["top1_agreement"],
        "draft_probability_at_teacher_argmax": draft.gather(-1, teacher_top).exp().flatten().tolist(),
    }


def run(args):
    identity, fingerprints, examples = load_sources(args.run_dir, args.window)
    dataset_hashes = [source["dataset_manifest_sha256"] for source in fingerprints]
    output = args.output_dir
    if output.exists():
        raise FileExistsError(f"Select a fresh mismatch directory: {output}")
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device, dtype = runtime_options(args.device, "float32")
    if device == "cuda":
        torch.cuda.set_device(args.gpu_index)
        torch.cuda.reset_peak_memory_stats()
    tokenizer, pair = prepare_models(offline=True)
    model = load_role(pair, "draft", device, dtype).requires_grad_(False)
    model.set_attn_implementation(identity["attention_backend"])
    output.mkdir(parents=True)
    data = output / "rows.jsonl"
    examples_by_id = {example.scored["sample_id"]: example for example in examples}
    total, positions, inference_seconds = 0, 0, 0.0
    started = time.perf_counter()
    with data.open("w", encoding="utf-8") as stream, torch.inference_mode():
        for record, teacher in iter_cache(args.cache, identity, dataset_hashes):
            example = examples_by_id.pop(record["sample_id"])
            if {k: v for k, v in record.items() if k != "number"} != example.index():
                raise ValueError("Cached supervision and draft prefixes do not align")
            prediction, _ = prepared_record(tokenizer, example.source)
            inference = time.perf_counter()
            (logits,) = logits_for(model, (prediction,), device)
            draft = log_probabilities(logits, identity["vocabulary_size"])
            if device == "cuda":
                torch.cuda.synchronize()
            inference_seconds += time.perf_counter() - inference
            # Keep only bounded transfer and reduction buffers for the teacher matrix.
            metrics = {key: [] for key in (
                "draft_kl", "draft_tv", "draft_top1_agreement", "draft_probability_at_teacher_argmax",
            )}
            for start in range(0, len(prediction.labels), 32):
                stop = start + 32
                full = torch.tensor(teacher[start:stop].copy(), device=device)
                values = mismatch(full, draft[start:stop], prediction.labels[start:stop])
                for key in metrics:
                    metrics[key].extend(values[key])
            stream.write(json.dumps({**record, **metrics}, allow_nan=False) + "\n")
            stream.flush()
            positions += len(prediction.labels)
            total += 1
            if total % 25 == 0 or not examples_by_id:
                print(f"{total}/{len(examples)} draft examples, {positions} positions", flush=True)
    if examples_by_id:
        raise ValueError("Cache omits samples required for mismatch")
    elapsed = time.perf_counter() - started
    atomic_json(output / "manifest.json", {
        "schema_version": 1, "score_configuration": identity, "dataset_sources": fingerprints,
        "draft": pair["draft"], "cache_manifest_sha256": sha256(args.cache / "manifest.json"),
        "cache_spec_sha256": sha256(args.cache / "spec.json"),
        "rows_sha256": sha256(data), "examples": total, "positions": positions,
        "device": device, "precision": "float32",
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "elapsed_seconds": elapsed, "draft_inference_seconds": inference_seconds,
        "gpu_hours": elapsed / 3600 if device == "cuda" else None,
        "source_sha256": {path: sha256(ROOT / path) for path in (
            "analysis/score_draft_mismatch.py", "analysis/sensitivity_scoring.py",
            "distillation/supervision_cache.py", "models/runtime.py",
        )},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
