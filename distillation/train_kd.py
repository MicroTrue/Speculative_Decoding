"""Run a first-answer-token knowledge distillation smoke test with LoRA."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import shutil
import time
from uuid import uuid4

import torch
from torch.nn import functional as F

from models.prepare_models import ROOT, prepare_models, snapshot_path


def select_examples(path, tokenizer, max_examples, max_context_tokens, seed):
    rows = []
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for line in source:
            digest.update(line)
            if line.strip():
                row = json.loads(line)
                if row["split"] == "train" and row["context_tokens"] <= max_context_tokens:
                    rows.append(row)
    if not rows:
        raise ValueError("No training prompts fit the context limit")

    examples = []
    for row in random.Random(seed).sample(rows, min(max_examples, len(rows))):
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if not ids or len(ids) != row["context_tokens"]:
            raise ValueError(f"Token count does not match the dataset for {row['sample_id']}")
        examples.append((row["sample_id"], torch.tensor([ids], dtype=torch.long)))
    return examples, digest.hexdigest()


def load_model(model_info, device, dtype):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        snapshot_path(model_info), local_files_only=True, trust_remote_code=False,
        dtype=dtype, device_map={"": device},
    )


def last_token_log_probs(model, input_ids):
    logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    return F.log_softmax(logits, dim=-1, dtype=torch.float32)


def forward_kl(draft_log_probs, teacher_log_probs):
    return F.kl_div(draft_log_probs, teacher_log_probs, reduction="batchmean", log_target=True)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def score_teacher(model_info, examples, device, dtype):
    teacher = load_model(model_info, device, dtype).eval()
    sync(device)
    started = time.perf_counter()
    scores = [last_token_log_probs(teacher, ids.to(device)).cpu() for _, ids in examples]
    sync(device)
    return scores, time.perf_counter() - started


@torch.no_grad()
def mean_training_kl(model, inputs, teacher_scores):
    model.eval()
    losses = [forward_kl(last_token_log_probs(model, ids), score)
              for ids, score in zip(inputs, teacher_scores)]
    return torch.stack(losses).mean().item()


def train_adapter(settings, examples, teacher_scores, args, dtype):
    from peft import LoraConfig, TaskType, get_peft_model

    model = load_model(settings["draft"], args.device, dtype)
    adapter = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.rank, lora_alpha=2 * args.rank,
        target_modules=["q_proj", "v_proj"],
    ))
    adapter.peft_config["default"].base_model_name_or_path = settings["draft"]["id"]
    adapter.peft_config["default"].revision = settings["draft"]["revision"]
    trainable = [parameter for parameter in adapter.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda" and dtype == torch.float16,
                                 init_scale=1024)
    inputs = [ids.to(args.device) for _, ids in examples]
    scores = [score.to(args.device) for score in teacher_scores]
    before = mean_training_kl(adapter, inputs, scores)
    if not math.isfinite(before):
        raise FloatingPointError("The initial training KL is nonfinite")

    adapter.train()
    sync(args.device)
    started = time.perf_counter()
    updates = 0
    for epoch in range(args.epochs):
        for start in range(0, len(inputs), args.accumulation_steps):
            end = min(start + args.accumulation_steps, len(inputs))
            optimizer.zero_grad(set_to_none=True)
            for ids, score in zip(inputs[start:end], scores[start:end]):
                loss = forward_kl(last_token_log_probs(adapter, ids), score)
                if not torch.isfinite(loss):
                    raise FloatingPointError("The training KL is nonfinite")
                scaler.scale(loss / (end - start)).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += int(scaler.get_scale() >= scale)
        print(f"Finished epoch {epoch + 1}/{args.epochs}", flush=True)
    sync(args.device)
    seconds = time.perf_counter() - started
    after = mean_training_kl(adapter, inputs, scores)
    if not updates or not math.isfinite(after):
        raise FloatingPointError("Training did not produce a finite updated adapter")

    return adapter, {
        "initial_train_kl": before,
        "final_train_kl": after,
        "optimizer_updates": updates,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "supervised_positions_processed": args.epochs * len(inputs),
        "prefix_tokens_processed": args.epochs * sum(ids.numel() for ids in inputs),
        "training_seconds": seconds,
    }


def save_run(adapter, report, directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    staged = directory.with_name(f".{directory.name}-{uuid4().hex}")
    staged.mkdir()
    try:
        adapter.save_pretrained(staged, save_embedding_layers=False)
        (staged / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(directory)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the shared GPU for the pinned Qwen pair.")
    if args.device == "cpu" and args.dtype == "float16":
        raise ValueError("Choose float32 for a CPU smoke test")
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)

    tokenizer, settings = prepare_models(weights="both", offline=True)
    if args.device == "cuda":
        weight_bytes = sum(file.stat().st_size for file in snapshot_path(settings["target"]).glob("*.safetensors"))
        required = weight_bytes * (2 if dtype == torch.float32 else 1)
        free, _ = torch.cuda.mem_get_info()
        if free < required:
            raise RuntimeError(f"The target weights alone require about {required / 2**30:.1f} GiB. "
                               f"This GPU has {free / 2**30:.1f} GiB free. Use the shared GPU.")

    examples, dataset_hash = select_examples(
        args.dataset, tokenizer, args.max_examples, args.max_context_tokens, args.seed,
    )
    versions = {package: version(package) for package in ("transformers", "peft", "accelerate", "tokenizers")}
    versions["torch"] = str(torch.__version__)
    print(f"Scoring {len(examples)} training prompts with the frozen target", flush=True)
    teacher_scores, scoring_seconds = score_teacher(settings["target"], examples, args.device, dtype)
    if args.device == "cuda":
        torch.cuda.empty_cache()

    print("Training the draft LoRA adapter", flush=True)
    adapter, metrics = train_adapter(settings, examples, teacher_scores, args, dtype)
    report = {
        "objective": "forward_kl",
        "supervision": "first answer prediction per training prefix",
        "models": {role: settings[role] for role in ("target", "draft")},
        "dataset": {"file": args.dataset.name, "sha256": dataset_hash, "split": "train",
                    "sample_ids": [sample for sample, _ in examples]},
        "settings": {name: value for name, value in vars(args).items() if name not in {"dataset", "output_dir"}},
        "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": versions,
        "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "teacher_scoring_seconds": scoring_seconds,
        **metrics,
    }
    if args.device == "cuda":
        report["teacher_scoring_gpu_hours"] = scoring_seconds / 3600
        report["training_gpu_hours"] = metrics["training_seconds"] / 3600
    save_run(adapter, report, args.output_dir)
    print(f"Saved adapter to {args.output_dir}. Training KL: "
          f"{metrics['initial_train_kl']:.4f} -> {metrics['final_train_kl']:.4f}")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data/generated/paired-retrieval/paired-retrieval.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--max-context-tokens", type=positive_int, default=1100)
    parser.add_argument("--max-examples", type=positive_int, default=2)
    parser.add_argument("--epochs", type=positive_int, default=2)
    parser.add_argument("--accumulation-steps", type=positive_int, default=1)
    parser.add_argument("--rank", type=positive_int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate must be finite and positive")
    run(args)


if __name__ == "__main__":
    main()
