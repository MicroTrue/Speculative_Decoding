"""Load pinned local Qwen weights with explicit device and precision checks."""

import math

from safetensors import safe_open
import torch
from transformers import AutoModelForCausalLM

from models.prepare_models import snapshot_path


def runtime_options(device="auto", dtype="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError("Choose cpu, cuda, or auto")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; check the driver and CUDA-enabled PyTorch installation")
    if dtype == "auto":
        dtype = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device == "cuda" else "float32"
    if dtype not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported precision")
    if device == "cpu" and dtype == "float16":
        raise ValueError("Use float32 for CPU correctness checks")
    if device == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bfloat16")
    return device, getattr(torch, dtype)


def weight_memory_bytes(snapshot, dtype):
    files = sorted(snapshot.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError("Model weights are not cached; prepare the requested weights first")
    parameters = 0
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                parameters += math.prod(weights.get_slice(key).get_shape())
    return parameters * torch.empty((), dtype=dtype).element_size()


def load_role(settings, role, device, dtype):
    if role not in {"target", "draft"}:
        raise ValueError("Unknown model role")
    snapshot = snapshot_path(settings[role])
    weight_bytes = weight_memory_bytes(snapshot, dtype)
    if device == "cuda":
        free, _ = torch.cuda.mem_get_info()
        minimum = int(weight_bytes * 1.25) + 128 * 1024 ** 2
        if minimum > free:
            raise RuntimeError(
                f"Insufficient free GPU memory for {role}: weights need about "
                f"{weight_bytes / 1024**3:.2f} GiB; only {free / 1024**3:.2f} GiB free. "
                "Use draft mode for local smoke checks or run the pair on a larger GPU."
            )
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=dtype, attn_implementation="eager",
    ).to(device).eval()
    if model.config.vocab_size != model.get_output_embeddings().weight.shape[0]:
        raise ValueError("Loaded output head differs from the configured vocabulary")
    return model
