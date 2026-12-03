"""Pinned Qwen2 student with differentiable, selective output projection."""

from dataclasses import dataclass
import hashlib
import math

import torch

from models.prepare_models import snapshot_path


@dataclass(frozen=True)
class LoRASettings:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")


def load_draft(draft):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        snapshot_path(draft), local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="sdpa",
    )


def lora_student(base, draft, settings, seed, gradient_checkpointing=False):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Qwen2ForCausalLM

    if not isinstance(base, Qwen2ForCausalLM):
        raise ValueError("B3-B requires a Qwen2 causal language model")
    if (settings.rank < 1 or settings.alpha < 1 or not math.isfinite(settings.dropout)
            or not 0 <= settings.dropout < 1 or not settings.target_modules
            or len(set(settings.target_modules)) != len(settings.target_modules)):
        raise ValueError("Invalid LoRA configuration")
    if not all(isinstance(layer.self_attn.get_submodule(name), torch.nn.Linear)
               for layer in base.model.layers for name in settings.target_modules):
        raise ValueError("LoRA targets must be Qwen2 attention linear layers")
    if any(parameter.device.type != "cpu" for parameter in base.parameters()):
        raise ValueError("Initialize the adapter on CPU before moving it to its training device")
    base.config.use_cache = False
    base.requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = get_peft_model(base, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=settings.rank, lora_alpha=settings.alpha,
            lora_dropout=settings.dropout, target_modules=list(settings.target_modules), bias="none",
        ))
    adapter = model.peft_config["default"]
    adapter.base_model_name_or_path = draft["id"]
    adapter.revision = draft["revision"]
    trainable = trainable_parameters(model)
    if len(trainable) != 2 * len(settings.target_modules) * len(base.model.layers):
        raise ValueError("Unexpected number of trainable LoRA matrices")
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def trainable_parameters(model):
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not parameters or any(".lora_A." not in name and ".lora_B." not in name for name in parameters):
        raise ValueError("Only LoRA matrices may be trainable")
    return parameters


def initialization_id(model):
    digest = hashlib.sha256()
    for name, parameter in sorted(trainable_parameters(model).items()):
        digest.update(name.encode() + b"\0")
        digest.update(str(tuple(parameter.shape)).encode() + b"\0")
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_initial_adapter(model, path):
    from safetensors.torch import save_file

    tensors = {name: parameter.detach().cpu().contiguous() for name, parameter in trainable_parameters(model).items()}
    if path.exists():
        raise FileExistsError(path)
    save_file(tensors, path)


def restore_initial_adapter(model, path):
    from safetensors.torch import load_file

    tensors = load_file(path)
    parameters = trainable_parameters(model)
    if tensors.keys() != parameters.keys() or any(value.shape != parameters[key].shape
                                                  or value.dtype != parameters[key].dtype
                                                  for key, value in tensors.items()):
        raise ValueError("Initial adapter is incompatible with the student LoRA configuration")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(tensors[name])


def student_logits(model, batch, *, selective=True):
    """Predict the flat teacher-row coordinates from the full padded context."""
    device = next(model.parameters()).device
    inputs = {"input_ids": batch.input_ids.to(device), "attention_mask": batch.attention_mask.to(device),
              "use_cache": False, "return_dict": True}
    if not selective:
        return batch.select_student_logits(model(**inputs).logits)
    causal_lm = model.get_base_model()
    hidden = causal_lm.model(**inputs).last_hidden_state
    rows = hidden[batch.sample_indices.to(device), batch.logit_positions.to(device)]
    return causal_lm.get_output_embeddings()(rows)
