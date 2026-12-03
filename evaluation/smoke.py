"""Check raw greedy correctness using tiny random models or pinned Qwen weights."""

import argparse
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import subprocess

import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from decoding.greedy import speculative_greedy, target_greedy
from models.prepare_models import ROOT, prepare_models
from models.runtime import load_role, runtime_options


SMOKE_PROMPTS = {
    "hello": "Reply with one word: hello.",
    "count": "Count from 1 to 10, separated by commas. Output only the numbers.",
    "explain": "Write two sentences explaining why the sky appears blue.",
}


def tiny_models(device, dtype):
    config = Qwen2Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False,
        attn_implementation="eager",
    )
    return (Qwen2ForCausalLM(config).to(device=device, dtype=dtype).eval(),
            Qwen2ForCausalLM(config).to(device=device, dtype=dtype).eval())


def source_state():
    base = ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT)]
    try:
        commit = subprocess.check_output(base + ["rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(base + ["status", "--porcelain"], text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def run_smoke(mode="tiny", device="auto", dtype="auto", max_new_tokens=8,
              draft_length=4, seed=42, download=False, output_dir=None,
              prompt_case="hello"):
    if max_new_tokens <= 0 or draft_length <= 0:
        raise ValueError("Generation and draft lengths must be positive")
    if prompt_case not in SMOKE_PROMPTS:
        raise ValueError("Unknown smoke prompt case")
    device, precision = runtime_options(device, dtype)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tokenizer = None
    settings = None
    if mode == "tiny":
        target, draft = tiny_models(device, precision)
        input_ids = torch.tensor([[1, 5, 7]], device=device)
    else:
        weights = "both" if mode == "pair" else "draft"
        tokenizer, settings = prepare_models(weights=weights, offline=not download)
        if mode == "pair":
            target = load_role(settings, "target", device, precision)
            draft = load_role(settings, "draft", device, precision)
        elif mode == "draft":
            target = draft = load_role(settings, "draft", device, precision)
        else:
            raise ValueError("Choose tiny, draft, or pair")
        # Built-in public prompts; no user text or local paths in reports.
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": SMOKE_PROMPTS[prompt_case]}],
            tokenize=False, add_generation_prompt=True,
        )
        input_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    eos = target.generation_config.eos_token_id
    baseline = target_greedy(target, input_ids, max_new_tokens, eos)
    assisted = speculative_greedy(target, draft, input_ids, max_new_tokens, draft_length, eos)
    policy = GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=eos,
        bos_token_id=target.config.bos_token_id,
        pad_token_id=target.config.pad_token_id, use_cache=False,
    )
    with torch.inference_mode():
        hf_tokens = target.generate(
            input_ids, attention_mask=torch.ones_like(input_ids), generation_config=policy,
        )[0, input_ids.shape[1]:].tolist()
    equivalent = baseline.token_ids == assisted.token_ids == hf_tokens
    if not (assisted.accepted_tokens <= assisted.proposed_tokens
            and len(assisted.token_ids) == assisted.accepted_tokens
            + assisted.correction_tokens + assisted.bonus_tokens):
        raise AssertionError("Decoder accounting invariant failed")
    report = {
        "schema_version": 1, "mode": mode, "purpose": "correctness_only_not_a_speed_benchmark",
        "cache_policy": "recompute_prefix", "policy": "raw_greedy_no_processors",
        "seed": seed, "device": device, "dtype": str(precision), "source": source_state(),
        "numerics": {
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cuda_matmul_allow_bf16_reduced_precision_reduction":
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        },
        "models": ({role: settings[role] for role in ("target", "draft")}
                   if mode == "pair" else {"draft": settings["draft"]} if settings else {"type": "tiny_random_qwen2"}),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "huggingface_hub", "tokenizers", "safetensors")},
        "prompt_tokens": input_ids.shape[1], "max_new_tokens": max_new_tokens,
        "draft_length": draft_length, "output_equivalent": equivalent,
        "prompt_case": prompt_case if mode != "tiny" else None,
        "baseline": asdict(baseline), "assisted": asdict(assisted), "hf_token_ids": hf_tokens,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "same_model_control": mode == "draft",
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{mode}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not equivalent:
        raise AssertionError("Target-only, assisted, and Transformers greedy outputs differ")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tiny", "draft", "pair"), default="tiny")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--draft-length", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-case", choices=tuple(SMOKE_PROMPTS), default="hello",
                        help="Built-in prompt for pretrained-model checks; tiny uses fixed token IDs")
    parser.add_argument("--download", action="store_true", help="Download requested pinned weights if needed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/raw/g1-smoke")
    args = parser.parse_args()
    report = run_smoke(**vars(args))
    print(json.dumps({key: report[key] for key in
                      ("mode", "device", "dtype", "output_equivalent", "assisted", "peak_allocated_bytes")}, indent=2))


if __name__ == "__main__":
    main()
