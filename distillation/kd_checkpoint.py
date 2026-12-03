"""Publish and resume adapter checkpoints compatible with Member A's loader."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import shutil
from tempfile import mkdtemp

import torch

from data.dataset_manifest import sha256
from distillation.kd_training import SHORT_MAX_INPUT_TOKENS, TrainingState, ratios
from distillation.supervision_sources import json_file, write_json
from evaluation.adapters import adapter_manifest


def json_digest(value):
    serialized = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def save_checkpoint(destination, model, optimizer, scheduler, state, provenance):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a fresh checkpoint: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        model.save_pretrained(staged, safe_serialization=True, save_embedding_layers=False)
        device = next(model.parameters()).device
        torch.save({
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "state": asdict(state),
            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }, staged / "trainer_state.pt")

        pair = provenance["models"]
        config = provenance["training"]
        write_json(staged / "handoff.json", {
            "status": "adapter_checkpoint", "variant": provenance["weighting"]["mechanism"],
            "base_model_id": pair["draft"]["id"], "base_model_revision": pair["draft"]["revision"],
            "target_model_revision": pair["target"]["revision"], "tokenizer_revision": pair["target"]["revision"],
            "adapter_sha256": sha256(staged / "adapter_model.safetensors"),
            "dataset_manifest_sha256": provenance["dataset_manifest_sha256"],
            "dataset_manifest_components": provenance["data_sources"],
            "training_tokens": state.supervised_tokens, "processed_input_tokens": state.input_tokens,
            "short_long_exposure": {"short_max_input_tokens": SHORT_MAX_INPUT_TOKENS, "counts": state.short_long},
            "optimizer": {"name": "AdamW", "learning_rate": config["learning_rate"],
                          "weight_decay": config["weight_decay"], "scheduler": config["scheduler"],
                          "warmup_updates": config["warmup_updates"]},
            "seed": config["seed"], "scoring_gpu_hours": 0.0,
            "training_gpu_hours": state.wall_seconds / 3600 if device.type == "cuda" else 0.0,
            "source_commit": provenance["source_commit"], "source_sha256": provenance["source_sha256"],
            "initialization_id": provenance["initialization_id"], "peft_version": provenance["versions"]["peft"],
            "optimizer_steps": state.updates, "training_metrics": ratios(state), "validation_metrics": {},
            "weighting": provenance["weighting"], "normalization": provenance["normalization"],
            "teacher_cache": provenance["teacher_cache"],
        })
        adapter_manifest(staged, pair)
        hashes = {path.name: sha256(path) for path in sorted(staged.iterdir()) if path.is_file()}
        write_json(staged / "checkpoint.json", {"schema_version": 1, "provenance": provenance, "artifacts": hashes})
        staged.rename(destination)
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def restore_checkpoint(directory, model, optimizer, scheduler, provenance):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    directory = Path(directory)
    manifest = json_file(directory / "checkpoint.json")
    if manifest["schema_version"] != 1 or manifest["provenance"] != provenance:
        raise ValueError("Incompatible checkpoint model, cache, weighting, code, runtime, or training settings")
    required = {"adapter_config.json", "adapter_model.safetensors", "handoff.json", "trainer_state.pt"}
    hashes = manifest["artifacts"]
    if (not required <= hashes.keys() or hashes.keys() - required - {"README.md"}
            or any(not (directory / name).is_file() or sha256(directory / name) != digest
                   for name, digest in hashes.items())):
        raise ValueError("Incomplete or damaged checkpoint artifacts")
    adapter_manifest(directory, provenance["models"])
    adapter_config = json_file(directory / "adapter_config.json")
    lora = provenance["lora"]
    if (adapter_config["revision"] != provenance["models"]["draft"]["revision"]
            or adapter_config["r"] != lora["rank"] or adapter_config["lora_alpha"] != lora["alpha"]
            or adapter_config["lora_dropout"] != lora["dropout"] or adapter_config["bias"] != "none"
            or sorted(adapter_config["target_modules"]) != sorted(lora["target_modules"])):
        raise ValueError("Checkpoint LoRA configuration differs")
    payload = torch.load(directory / "trainer_state.pt", map_location="cpu", weights_only=True)
    state = TrainingState(**payload["state"])
    count = len(provenance["sample_ids"])
    if (state.epoch < 0 or not 0 <= state.offset < count
            or not 0 < state.updates <= provenance["training"]["max_updates"]
            or state.updates != payload["scheduler"]["last_epoch"]
            or state.examples != state.epoch * count + state.offset):
        raise ValueError("Checkpoint cursor or optimizer-update count differs")
    stored = load_file(directory / "adapter_model.safetensors")
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if stored.keys() != expected.keys() or any(value.shape != expected[key].shape or value.dtype != expected[key].dtype
                                               for key, value in stored.items()):
        raise ValueError("Checkpoint adapter tensors do not match the student")

    set_peft_model_state_dict(model, stored)
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    if any(not torch.equal(value.detach().cpu(), stored[key]) for key, value in loaded.items()):
        raise ValueError("Checkpoint adapter tensors failed to load exactly")
    scheduler.load_state_dict(payload["scheduler"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng"])
    random.setstate(payload["python_rng"])
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return state
