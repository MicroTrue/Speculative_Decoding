"""Score the complete B4-C held-out comparison with transient teacher rows."""

import argparse
from bisect import bisect_left
from contextlib import nullcontext
from importlib.metadata import version
import json
from pathlib import Path
import time

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from analysis.measure_sensitivity import prepared_record
from analysis.sensitivity_report import read_run
from analysis.sensitivity_scoring import compare_logp, log_probabilities, logits_for
from data.dataset_manifest import sha256
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, json_lines, run_identity, validate_alignment, write_json
from evaluation.adapters import adapter_manifest, load_adapter
from models.prepare_models import MODEL_CONFIG, prepare_models
from models.runtime import load_role, runtime_options


WORKLOADS = {"retrieval": (16, 80), "pg19": (9, 2944), "ultrachat": (9, 2138)}
METHODS = ("M2", "M3", "M3-Random", "M4", "M5", "M-Entropy")
METRICS = ("kl", "tv", "top1", "teacher_top1_probability", "reference_top1")


def checkpoints(index_path, pair):
    index = json_file(index_path)
    if index["models"] != pair or len(index["checkpoints"]) != 18:
        raise ValueError("B4-B checkpoint index does not cover the pinned pair and all 18 checkpoints")
    entries, common = {}, None
    for expected in index["checkpoints"]:
        path = Path(expected["directory"])
        manifest = json_file(path / "checkpoint.json")
        allowed = {"adapter_config.json", "adapter_model.safetensors", "handoff.json", "trainer_state.pt"}
        artifacts = manifest["artifacts"]
        if (manifest["schema_version"] != 1 or not allowed <= artifacts.keys() or artifacts.keys() - allowed - {"README.md"}
                or any(sha256(path / filename) != checksum for filename, checksum in artifacts.items())):
            raise ValueError(f"Checkpoint artifact differs from its source manifest: {path.name}")
        contract = adapter_manifest(path, pair)
        provenance = manifest["provenance"]
        training = {key: provenance[key] for key in ("models", "tokenizer", "sample_ids", "cohort_sha256", "order_sha256",
                                                      "teacher_cache", "initialization_id", "training", "lora", "precision",
                                                      "source_sha256", "deterministic_algorithms")}
        if common is not None and training != common:
            raise ValueError("Shared training initialization, exposure, code, or runtime differs")
        common = training
        method, passes = expected["method"], expected["passes"]
        steps = 12 * passes
        if (expected["validation_status"] != "passed" or (method, passes) in entries
                or contract["variant"] != method or contract["verified_adapter_sha256"] != expected["adapter_sha256"]
                or contract["optimizer_steps"] != expected["updates"] or expected["updates"] != steps
                or contract["training_tokens"] != 7443 * passes or contract["processed_input_tokens"] != 518482 * passes
                or expected["weighting"] != provenance["weighting"] or contract["initialization_id"] != common["initialization_id"]):
            raise ValueError("Checkpoint identity or exposure does not match the validated comparison")
        entries[(method, passes)] = (path, expected, load_file(path / "adapter_model.safetensors"))
    if set(entries) != {(method, passes) for method in METHODS for passes in (1, 3, 5)}:
        raise ValueError("Missing method or training pass")
    return entries, common


def validation_rows(root, scores, pair):
    plan = json_file(root / "validation.json")
    if (plan["split"] != "validation" or plan["model_and_tokenizer"]["model_pair_sha256"] != sha256(MODEL_CONFIG)
            or plan["model_and_tokenizer"]["tokenizer"] != pair["target"]):
        raise ValueError("Validation split or tokenizer does not match the pinned pair")
    for workload, (count, positions) in WORKLOADS.items():
        sources = plan["datasets"][workload]
        manifest = root / sources["manifest"]
        manifest_data = json_file(manifest)
        payload = manifest.parent / manifest_data["artifact"]["path"]
        rows = json_lines(payload)
        score_meta, scored = read_run(scores / workload)
        if (set(manifest_data["splits"]) != {"validation"} or manifest_data["dataset_name"] != workload
                or sha256(manifest) != sources["manifest_sha256"] or sha256(payload) != sources["payload_sha256"]
                or score_meta["dataset_manifest_sha256"] != sources["manifest_sha256"]
                or score_meta["dataset_payload_sha256"] != sources["payload_sha256"]
                or run_identity(score_meta, DEFAULT_WINDOW) != plan["model_and_tokenizer"]
                or score_meta["configuration"]["split"] != "validation"
                or not len(rows) == len(scored) == len(sources["rows"]) == count
                or sum(row["response_tokens"] for row in rows) != positions
                or len({row["sample_id"] for row in rows}) != count):
            raise ValueError(f"Frozen validation files or sample budget differ: {workload}")
        for row, observation, frozen in zip(rows, scored, sources["rows"]):
            if row["split"] != "validation" or row["sample_id"] != frozen["sample_id"]:
                raise ValueError("Validation row differs from its index")
            validate_alignment(row, observation, DEFAULT_WINDOW, 151936)
            yield workload, row, observation, frozen, sources["manifest_sha256"]


def score_alignment(target_logp, model, prediction, device):
    student = log_probabilities(logits_for(model, [prediction], device)[0], 151936)
    comparison = compare_logp(target_logp, student, prediction.labels)
    teacher_argmax = target_logp.argmax(-1, keepdim=True)
    teacher_probability = student.gather(-1, teacher_argmax).squeeze(-1).exp().tolist()
    return {"kl": comparison["kl"], "tv": comparison["tv"], "top1": comparison["top1_agreement"],
            "teacher_top1_probability": teacher_probability,
            "reference_top1": [a == b for a, b in zip(comparison["local_argmax"], prediction.labels)]}


def validation_examples(root, scores, pair):
    bins = json_file(root / "validation.json")["sensitivity"]["raw_training_quintile_edges"]
    for workload, row, frozen_score, indexed, manifest_sha in validation_rows(root, scores, pair):
        raw = frozen_score["local"][DEFAULT_WINDOW]["kl"]
        context = indexed["context_category"]
        if isinstance(context, list):
            context = "\u2013".join(map(str, context))
        fixed = {
            "dataset": workload, "sample_id": row["sample_id"], "group_id": row["group_id"],
            "context_category": str(context), "input_context_tokens": row["context_tokens"],
            "distance_category": row.get("target_dependency_distance"),
            "teacher_all_correct": frozen_score["all_tokens_correct_teacher_forced"],
            "validation_manifest_sha256": manifest_sha, "positions": frozen_score["prediction_positions"],
            "reference_ids": frozen_score["reference_token_ids"], "raw_sensitivity": raw,
            "quintile": [bisect_left(bins[workload], value) + 1 for value in raw],
        }
        yield row, frozen_score["teacher_argmax"], fixed


def score_examples(args, pair, entries, samples, provenance, *, include_baseline=True):
    started_total = time.perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    device, dtype = runtime_options(args.device, "float32")
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        if args.gpu_memory_mib is not None:
            _, total = torch.cuda.mem_get_info()
            torch.cuda.set_per_process_memory_fraction(args.gpu_memory_mib * 1024**2 / total)
        torch.cuda.reset_peak_memory_stats()
    elif args.offload_between_models or args.gpu_memory_mib is not None:
        raise ValueError("GPU offload and memory caps require --device cuda")
    tokenizer, _ = prepare_models(weights="both", offline=True)
    weight_device = "cpu" if args.offload_between_models else device
    target = load_role(pair, "target", weight_device, dtype)
    draft, _ = load_adapter(load_role(pair, "draft", weight_device, dtype), next(iter(entries.values()))[0], pair)
    for model in (target, draft):
        model.set_attn_implementation("sdpa")
    for _, _, weights in entries.values():
        updated = set_peft_model_state_dict(draft, weights)
        loaded = get_peft_model_state_dict(draft, save_embedding_layers=False)
        if updated.unexpected_keys or loaded.keys() != weights.keys() or any(not torch.equal(loaded[k].cpu(), v) for k, v in weights.items()):
            raise ValueError("An adapter did not load bit for bit into the frozen draft")
    variants = {("M0", 0): (None, None)} if include_baseline else {}
    variants.update({key: (entry["adapter_sha256"], weights) for key, (_, entry, weights) in entries.items()})
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "provenance.json", {
        **provenance, "models": pair, "teacher_distribution_reuse": "one sample, all variants",
        "precision": "float32", "attention_backend": "sdpa", "tf32_enabled": False, "device": device,
        "offload_between_models": args.offload_between_models, "gpu_memory_cap_mib": args.gpu_memory_mib,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "tokenizers")},
    })
    teacher_drift = scored_rows = total_positions = 0
    started = time.perf_counter()
    with torch.inference_mode(), (args.output / "rows.jsonl").open("x", encoding="utf-8", newline="\n", buffering=1) as stream:
        for number, (row, frozen_argmax, fixed) in enumerate(samples, start=1):
            prediction, coordinates = prepared_record(tokenizer, row)
            if (list(prediction.labels) != fixed["reference_ids"]
                    or coordinates["prediction_positions"] != fixed["positions"]):
                raise ValueError(f"Tokenized alignment coordinates differ for {row['sample_id']}")
            if args.offload_between_models:
                target.to(device)
            teacher = log_probabilities(logits_for(target, [prediction], device)[0], 151936)
            if args.offload_between_models:
                target.cpu()
                torch.cuda.empty_cache()
                draft.to(device)
            teacher_drift += sum(a != b for a, b in zip(teacher.argmax(-1).tolist(), frozen_argmax, strict=True))
            n = len(prediction.labels)
            total_positions += n
            for (name, passes), (adapter_sha, weights) in variants.items():
                if weights is not None:
                    set_peft_model_state_dict(draft, weights)
                with draft.disable_adapter() if weights is None else nullcontext():
                    metrics = score_alignment(teacher, draft, prediction, device)
                stream.write(json.dumps({**fixed, "method": name, "passes": passes, "checkpoint_sha256": adapter_sha,
                                         **metrics}, allow_nan=False) + "\n")
                scored_rows += 1
            del teacher
            if args.offload_between_models:
                draft.cpu()
                torch.cuda.empty_cache()
            print(f"{number}/{len(samples)} {fixed['dataset']} example, {n} supervised positions across {len(variants)} variants", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
    write_json(args.output / "summary.json", {"examples": len(samples), "variants": len(variants), "rows": scored_rows,
               "positions_per_variant": total_positions, "teacher_top1_changes_from_frozen": teacher_drift,
               "elapsed_seconds": time.perf_counter() - started, "total_seconds": time.perf_counter() - started_total, "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
               "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else 0,
               "rows_sha256": sha256(args.output / "rows.jsonl")})


def run(args):
    pair = json_file(MODEL_CONFIG)
    entries, audit = checkpoints(args.checkpoint_index, pair)
    samples = list(validation_examples(args.validation, args.scores, pair))
    if len(samples) != 34:
        raise ValueError("Validation must contain the full frozen 34-example cohort")
    score_examples(args, pair, entries, samples, {
        "training_audit": audit, "checkpoint_index_sha256": sha256(args.checkpoint_index),
        "validation_sha256": sha256(args.validation / "validation.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-index", type=Path, required=True)
    parser.add_argument("--validation", type=Path, default=Path("data/processed/b4a-validation-final"))
    parser.add_argument("--scores", type=Path, default=Path("results/raw/b4a-sensitivity"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--offload-between-models", action="store_true", help="Only one model's weights reside on GPU at a time")
    parser.add_argument("--gpu-memory-mib", type=int, help="Cap this process's CUDA allocator in MiB")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
