"""Train or resume one LoRA draft from frozen B3-A teacher supervision."""

import argparse
from dataclasses import asdict, fields
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import re
import subprocess
import time

import torch

from data.dataset_manifest import sha256
from distillation.kd_checkpoint import json_digest, restore_checkpoint, save_checkpoint
from distillation.kd_data import CachedKDCohort
from distillation.kd_objective import kd_objective
from distillation.kd_student import (
    LoRASettings, initialization_id, load_draft, lora_student, restore_initial_adapter, student_logits, trainable_parameters,
)
from distillation.kd_training import TrainingSettings, TrainingState, make_optimizer, ratios, train
from distillation.kd_weights import MECHANISMS, WeightConfig
from distillation.supervision_sources import json_file, write_json
from evaluation.adapters import load_adapter
from models.prepare_models import MODEL_CONFIG, ROOT


def verify_projection(model, batch):
    """Compare both projection paths and their gradients on one frozen batch."""
    parameters = tuple(trainable_parameters(model).values())
    model.eval()
    results = []
    for selective in (False, True):
        logits = student_logits(model, batch, selective=selective)
        objective = kd_objective(logits, batch.teacher_logp, batch.weights)
        gradients = torch.autograd.grad(objective.weighted_loss, parameters)
        results.append((logits.detach(), objective.per_token.detach(), objective.weighted_loss.detach(), *gradients))
        del logits, objective, gradients
    ordinary, selective = results
    atol, rtol = 2e-4, 3e-4
    for left, right in zip(ordinary, selective):
        torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
    if not any(torch.count_nonzero(gradient).item() for gradient in selective[3:]):
        raise ValueError("The selective student path produced no adapter gradients")
    return {"sample_ids": list(batch.sample_ids), "input_tokens": int(batch.attention_mask.sum()),
            "supervised_positions": batch.positions.numel(), "absolute_tolerance": atol, "relative_tolerance": rtol,
            "max_logit_delta": (ordinary[0] - selective[0]).abs().max().item(),
            "max_token_kl_delta": (ordinary[1] - selective[1]).abs().max().item(),
            "weighted_loss_delta": (ordinary[2] - selective[2]).abs().item(),
            "max_gradient_delta": max((a - b).abs().max().item() for a, b in zip(ordinary[3:], selective[3:])),
            "weighted_kd": selective[2].item(), "unweighted_kd": selective[1].mean().item()}


def cache_fingerprint(cohort):
    return {"manifest_sha256": sha256(cohort.cache_dir / "manifest.json"),
            "spec_sha256": cohort.manifest["spec_sha256"], "vocabulary": cohort.vocabulary}


def build_provenance(args, cohort, dataset, config, lora, pair, model, device):
    source_commit = args.source_commit
    if source_commit is None:
        source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("Provide the full source commit for this working tree")
    package_versions = {name: version(name) for name in ("torch", "transformers", "peft", "accelerate", "numpy")}
    package_versions["python"] = platform.python_version()
    names = ("kd_data", "kd_weights", "kd_objective", "kd_student", "kd_training", "kd_checkpoint",
             "train_cached_kd", "sensitivity_weights", "supervision_sources", "supervision_cache")
    sources = {f"distillation/{name}.py": sha256(ROOT / f"distillation/{name}.py") for name in names}
    sources["analysis/measure_sensitivity.py"] = sha256(ROOT / "analysis/measure_sensitivity.py")
    if args.profile == "b5":
        sources["distillation/b5a3_training.py"] = sha256(ROOT / "distillation/b5a3_training.py")
    lora_settings = {**asdict(lora), "target_modules": list(lora.target_modules)}
    return {
        "models": {key: pair[key] for key in ("draft", "target")}, "tokenizer": cohort.identity["tokenizer"],
        "profile": args.profile, "sample_ids": [row["sample_id"] for row in dataset.index],
        "cohort_sha256": sha256(args.cohort_manifest) if args.cohort_manifest else None,
        "order_sha256": sha256(args.order_manifest) if args.order_manifest else None,
        "data_sources": cohort.sources, "dataset_manifest_sha256": json_digest(cohort.sources),
        "teacher_cache": cache_fingerprint(cohort),
        "normalization": {"sensitivity_sha256": cohort.normalization_sha256,
                          "mismatch_fit_sha256": json_digest(dataset.plan.mismatch_fit) if dataset.plan.mismatch_fit else None,
                          "entropy_fit_sha256": json_digest(dataset.plan.entropy_fit) if dataset.plan.entropy_fit else None,
                          "b2c_statistics_sha256": sha256(args.b2c_statistics) if args.b2c_statistics else None},
        "weighting": {**asdict(dataset.plan.config), "effective_alpha": dataset.plan.alpha,
                      "weights_sha256": hashlib.sha256(dataset.plan.values.astype("<f8", copy=False).tobytes()).hexdigest()},
        "weight_statistics": dataset.plan.statistics,
        "training": asdict(config), "lora": lora_settings, "initialization_id": initialization_id(model),
        "initial_adapter_sha256": sha256(args.initial_adapter) if args.initial_adapter else None,
        "deterministic_algorithms": args.deterministic,
        "device_type": device.type, "precision": "float32",
        "cuda_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
        "versions": package_versions, "source_commit": source_commit, "source_sha256": sources,
    }


def cohort_samples(args, cohort):
    if args.cohort_manifest is None:
        return args.sample_id
    frozen = json_file(args.cohort_manifest)
    if (frozen["profile"] != args.profile or frozen["teacher_cache"] != cache_fingerprint(cohort)
            or frozen["data_sources"] != cohort.sources or frozen["sensitivity_sha256"] != cohort.normalization_sha256
            or frozen["b2c_statistics_sha256"] != (sha256(args.b2c_statistics) if args.b2c_statistics else None)):
        raise ValueError("Frozen cohort manifest fingerprints differ")
    return [row["sample_id"] for row in frozen["rows"]]


def frozen_orders(path, cohort_path, dataset, config):
    if path is None:
        return None
    if cohort_path is None:
        raise ValueError("A frozen order requires the corresponding cohort manifest")
    manifest = json_file(path)
    ids = [row["sample_id"] for row in dataset.index]
    expected = list(range(len(ids)))
    orders = manifest["orders"]
    if (manifest["cohort_sha256"] != sha256(cohort_path) or manifest["sample_ids"] != ids
            or manifest["microbatch_size"] != config.microbatch_size
            or manifest["accumulation_steps"] != config.accumulation_steps
            or manifest["seed"] != config.seed or not orders
            or any(sorted(order) != expected for order in orders)
            or config.max_updates != len(orders) * math.ceil(len(ids) / (config.microbatch_size * config.accumulation_steps))):
        raise ValueError("Frozen order differs from the selected cohort or the complete-pass training budget")
    return orders


@torch.no_grad()
def diagnostic(model, dataset, indices, keep_logits=False):
    model.eval()
    weighted = unweighted = denominator = 0.0
    count = 0
    predictions, stored = [], []
    for i in indices:
        batch = dataset.collate([dataset[i]])
        logits = student_logits(model, batch)
        loss = kd_objective(logits, batch.teacher_logp, batch.weights)
        weighted += loss.weighted_numerator.item()
        unweighted += loss.unweighted_numerator.item()
        denominator += loss.weight_denominator.item()
        count += loss.supervised_token_count
        predictions.append({"sample_id": batch.sample_ids[0], "argmax": logits.argmax(-1).tolist()})
        if keep_logits:
            stored.append(logits.cpu())
    return {"weighted_kd": weighted / denominator, "unweighted_kd": unweighted / count,
            "supervised_tokens": count, "weight_denominator": denominator, "predictions": predictions}, stored


def verify_reload(model, draft, pair, checkpoint, dataset, indices, live, live_logits, device):
    from peft import get_peft_model_state_dict

    model.cpu()
    fresh, manifest = load_adapter(load_draft(draft), checkpoint, pair)
    live_adapter = get_peft_model_state_dict(model, save_embedding_layers=False)
    reloaded_adapter = get_peft_model_state_dict(fresh, save_embedding_layers=False)
    if live_adapter.keys() != reloaded_adapter.keys():
        raise ValueError("Reloaded adapter keys differ")
    for name, tensor in live_adapter.items():
        torch.testing.assert_close(tensor, reloaded_adapter[name], atol=0, rtol=0)
    fresh.to(device)
    reloaded, reloaded_logits = diagnostic(fresh, dataset, indices, keep_logits=True)
    atol, rtol = 2e-4, 3e-4
    for left, right in zip(live_logits, reloaded_logits):
        torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
    if live["predictions"] != reloaded["predictions"] or abs(live["unweighted_kd"] - reloaded["unweighted_kd"]) > 1e-5:
        raise ValueError("Reloaded adapter predictions or diagnostic KL differ")
    return {"adapter_tensors_exact": len(live_adapter), "logit_atol": atol, "logit_rtol": rtol,
            "max_logit_delta": max((a - b).abs().max().item() for a, b in zip(live_logits, reloaded_logits)),
            "unweighted_kd_delta": abs(live["unweighted_kd"] - reloaded["unweighted_kd"]),
            "argmax_exact": True, "handoff_verified_sha256": manifest["verified_adapter_sha256"]}


def run(args, checkpoint_validator=None, *, cohort=None):
    started = time.perf_counter()
    config = TrainingSettings(**{field.name: getattr(args, field.name) for field in fields(TrainingSettings)})
    stop_after = config.max_updates if args.stop_after_update is None else args.stop_after_update
    if not 0 < stop_after <= config.max_updates or args.save_every < 0:
        raise ValueError("Stop and checkpoint intervals must fit the optimizer-update budget")
    if any(not 0 < step <= config.max_updates for step in args.save_at_update):
        raise ValueError("Checkpoint updates must fit the training budget")
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output_dir}")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"} or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select CPU or one available CUDA device")
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(args.deterministic)
    random.seed(config.seed)
    torch.random.default_generator.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(config.seed)

    if cohort is None:
        if args.profile == "b5":
            raise ValueError("Run the frozen B5 plan through distillation.b5a3_training")
        cohort = CachedKDCohort.from_profile(args.raw_dir, args.profile, args.b2c_statistics)
    dataset = cohort.dataset(WeightConfig(args.mechanism, args.alpha, args.match_added_mass, args.sensitivity_alpha),
                             cohort_samples(args, cohort))
    indices = list(range(len(dataset)))
    orders = frozen_orders(args.order_manifest, args.cohort_manifest, dataset, config)
    diagnostic_ids = set(args.diagnostic_sample_id or ())
    diagnostic_indices = [i for i, row in enumerate(dataset.index) if row["sample_id"] in diagnostic_ids]
    if len(diagnostic_indices) != len(diagnostic_ids) or args.verify_reload and not diagnostic_indices:
        raise ValueError("Reload verification requires diagnostic sample IDs in the training cohort")
    pair = json_file(MODEL_CONFIG)
    lora = LoRASettings(args.rank, args.lora_alpha, args.lora_dropout, tuple(args.target_modules))
    model = lora_student(load_draft(pair["draft"]), pair["draft"], lora, config.seed, config.gradient_checkpointing)
    if args.initial_adapter:
        restore_initial_adapter(model, args.initial_adapter)
    provenance = build_provenance(args, cohort, dataset, config, lora, pair, model, device)
    if args.expected_initialization_id and provenance["initialization_id"] != args.expected_initialization_id:
        raise ValueError("Initial adapter does not match the frozen tensor fingerprint")
    model.to(device)
    trainable = sum(parameter.numel() for parameter in trainable_parameters(model).values())
    frozen = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
    optimizer, scheduler = make_optimizer(model, config)
    state = restore_checkpoint(args.resume, model, optimizer, scheduler, provenance) if args.resume else TrainingState()
    if stop_after <= state.updates:
        raise ValueError("Resume requires a stop update beyond the checkpoint cursor")
    if orders is not None and not 0 <= state.epoch < len(orders):
        raise ValueError("Checkpoint cursor is outside the frozen training order")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "run.json", provenance)

    projection = None
    if args.verify_projection:
        batch = dataset.collate([dataset[indices[0]]])
        projection = verify_projection(model, batch)
        if device.type == "cuda":
            projection["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
    initial_adapter = initialization_id(model)
    frozen_versions = [parameter._version for parameter in model.parameters() if not parameter.requires_grad]
    initial_diagnostic = diagnostic(model, dataset, diagnostic_indices)[0] if diagnostic_indices else None

    def frozen_unchanged():
        return frozen_versions == [parameter._version for parameter in model.parameters() if not parameter.requires_grad]

    with (args.output_dir / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        def log(event):
            stream.write(json.dumps(event, allow_nan=False) + "\n")

        def on_update(current):
            if (current.updates == stop_after or current.updates in args.save_at_update
                    or args.save_every and current.updates % args.save_every == 0):
                if not frozen_unchanged():
                    raise ValueError("Frozen student parameters were modified during training")
                checkpoint = args.output_dir / f"step-{current.updates:06d}"
                save_checkpoint(checkpoint, model, optimizer, scheduler, current, provenance)
                if checkpoint_validator is not None:
                    checkpoint_validator(checkpoint, current, provenance)

        train(model, dataset, indices, config, optimizer, scheduler, state, log=log, on_update=on_update,
              stop_after=stop_after, orders=orders)

    if not frozen_unchanged():
        raise ValueError("Frozen student parameters were modified during training")
    final_adapter = initialization_id(model)
    final_diagnostic, logits = diagnostic(model, dataset, diagnostic_indices, args.verify_reload) if diagnostic_indices else (None, [])
    checkpoint = args.output_dir / f"step-{state.updates:06d}"
    reload = verify_reload(model, pair["draft"], pair, checkpoint, dataset, diagnostic_indices, final_diagnostic,
                           logits, device) if args.verify_reload else None
    checkpoint_bytes = sum(p.stat().st_size for p in checkpoint.iterdir() if p.is_file())
    summary = {**asdict(state), **ratios(state), "projection_validation": projection,
               "trainable_parameters": trainable, "frozen_parameters": frozen, "frozen_unchanged": True,
               "adapter_changed": final_adapter != initial_adapter, "final_adapter_sha256": final_adapter,
               "initial_diagnostic": initial_diagnostic, "final_diagnostic": final_diagnostic, "reload_validation": reload,
               "elapsed_seconds": time.perf_counter() - started, "final_checkpoint_bytes": checkpoint_bytes}
    write_json(args.output_dir / "summary.json", summary)
    print(f"{args.mechanism}: updates={state.updates} examples={state.examples} "
          f"supervised={state.supervised_tokens} weighted_kl={summary['weighted_kd']:.6f}", flush=True)


def training_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--profile", choices=("pilot", "smoke", "b5"), required=True)
    parser.add_argument("--b2c-statistics", type=Path)
    cohort_options = parser.add_mutually_exclusive_group()
    cohort_options.add_argument("--sample-id", action="append")
    cohort_options.add_argument("--cohort-manifest", type=Path)
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--expected-initialization-id")
    parser.add_argument("--order-manifest", type=Path)
    parser.add_argument("--diagnostic-sample-id", action="append")
    parser.add_argument("--mechanism", choices=MECHANISMS, default="M2")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--match-added-mass", action="store_true")
    parser.add_argument("--sensitivity-alpha", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-update", type=int)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-at-update", type=int, action="append", default=[])
    parser.add_argument("--verify-projection", action="store_true")
    parser.add_argument("--verify-reload", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--trace-updates", action="store_true")
    parser.add_argument("--profile-compute", action="store_true")
    parser.add_argument("--rank", type=int, default=LoRASettings.rank)
    parser.add_argument("--lora-alpha", type=int, default=LoRASettings.alpha)
    parser.add_argument("--lora-dropout", type=float, default=LoRASettings.dropout)
    parser.add_argument("--target-modules", nargs="+", default=LoRASettings.target_modules)
    parser.add_argument("--ordinary-projection", action="store_false", dest="selective")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--max-updates", type=int, required=True)
    parser.add_argument("--scheduler", choices=("constant", "linear", "cosine"), default=TrainingSettings.scheduler)
    for name in ("microbatch_size", "accumulation_steps", "warmup_updates", "seed",
                 "learning_rate", "weight_decay", "gradient_clip"):
        default = getattr(TrainingSettings, name)
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    return parser


def main():
    run(training_parser().parse_args())


if __name__ == "__main__":
    main()
