"""Index audited B5 checkpoints and package adapters for Member A."""

import argparse
import hashlib
from pathlib import Path
import tarfile

from safetensors.torch import load_file

from data.dataset_manifest import sha256
from distillation.b5a3_training import inference_export, plan_config
from distillation.supervision_sources import json_file, write_json
from evaluation.adapters import adapter_manifest


def training_tensor_fingerprint(path):
    digest = hashlib.sha256()
    for name, tensor in sorted(load_file(path).items()):
        # PEFT strips the active adapter name when it serializes the matrices.
        training_name = name.removesuffix(".weight") + ".default.weight"
        digest.update(training_name.encode() + b"\0")
        digest.update(str(tuple(tensor.shape)).encode() + b"\0")
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_entry(directory, config, method, passes):
    checkpoint = json_file(directory / "checkpoint.json")
    audit_path = directory.parent / f"validated-{directory.name}.json"
    audit = json_file(audit_path)
    contract = adapter_manifest(directory, config["models"])
    source = checkpoint["provenance"]
    budget = config["scheduled_checkpoints"][str(passes)]
    weight = config["weightings"]["1.0"][method]
    expected_weighting = {
        **weight["configuration"], "effective_alpha": weight["effective_alpha"],
        "weights_sha256": weight["weights_sha256"],
    }
    required = {"adapter_config.json", "adapter_model.safetensors", "handoff.json", "trainer_state.pt"}
    artifacts = checkpoint["artifacts"]
    if (checkpoint["schema_version"] != 1 or not required <= artifacts.keys()
            or artifacts.keys() - required - {"README.md"}
            or any(sha256(directory / file) != checksum for file, checksum in artifacts.items())
            or audit["validation_status"] != "passed" or not audit["frozen_parameters_verified"]
            or audit["adapter_tensors_reloaded_exactly"] != 192 or audit["budget"] != budget
            or (audit["method"], audit["passes"], audit["updates"]) != (method, passes, budget["updates"])
            or audit["adapter_sha256"] != contract["verified_adapter_sha256"]
            or training_tensor_fingerprint(directory / "adapter_model.safetensors") != audit["adapter_tensor_sha256"]
            or contract["variant"] != method or contract["optimizer_steps"] != budget["updates"]
            or contract["processed_input_tokens"] != budget["processed_input_tokens"]
            or contract["training_tokens"] != budget["supervised_positions"]
            or contract["initialization_id"] != config["initial_adapter"]["tensor_sha256"]
            or source["initial_adapter_sha256"] != config["initial_adapter"]["sha256"]
            or source["initialization_id"] != contract["initialization_id"]
            or source["cohort_sha256"] != config["cohort_sha256"]
            or source["order_sha256"] != config["order_sha256"]
            or source["teacher_cache"] != config["cache"] or source["weighting"] != expected_weighting
            or audit["weighting"] != expected_weighting or not source["deterministic_algorithms"]
            or source["training"] != config["training"] or source["lora"] != config["lora"]
            or source["precision"] != config["precision"]):
        raise ValueError(f"Checkpoint, training provenance, or pass audit differs: {directory}")
    return {
        **audit, "directory": str(directory.resolve()),
        "checkpoint_sha256": sha256(directory / "checkpoint.json"), "audit_sha256": sha256(audit_path),
    }, source


def index_checkpoints(root, plan):
    config = plan_config(plan)
    entries, common = [], None
    for method in config["methods"]:
        for number, budget in config["scheduled_checkpoints"].items():
            directory = root / method / f"step-{budget['updates']:06d}"
            entry, source = checkpoint_entry(directory, config, method, int(number))
            shared = {key: source[key] for key in (
                "models", "tokenizer", "sample_ids", "cohort_sha256", "order_sha256", "teacher_cache",
                "initialization_id", "training", "lora", "precision", "versions", "source_commit",
                "source_sha256", "deterministic_algorithms",
            )}
            if common is not None and shared != common:
                raise ValueError("Training provenance differs across the four methods")
            common = shared
            entries.append(entry)
    write_json(root / "checkpoint-index.json", {
        "models": config["models"], "plan_sha256": sha256(plan / "experiments.json"),
        "training_audit": common, "checkpoints": entries,
    })


def evaluation_entries(index_path, plan):
    config = plan_config(plan)
    expected = {(method, int(number)) for method in config["methods"] for number in config["scheduled_checkpoints"]}
    index = json_file(index_path)
    if (index["models"] != config["models"] or index["plan_sha256"] != sha256(plan / "experiments.json")
            or len(index["checkpoints"]) != len(expected)
            or {(item["method"], item["passes"]) for item in index["checkpoints"]} != expected):
        raise ValueError("Index does not cover all 12 frozen B5 checkpoints")
    entries = {}
    for item in index["checkpoints"]:
        key = item["method"], item["passes"]
        directory = Path(item["directory"])
        entry, _ = checkpoint_entry(directory, config, *key)
        if entry != item:
            raise ValueError(f"Indexed checkpoint or audit differs: {directory}")
        entries[key] = directory, entry, load_file(directory / "adapter_model.safetensors")
    return entries, index["training_audit"]


def package(root, plan, method, passes):
    config = plan_config(plan)
    budget = config["scheduled_checkpoints"][str(passes)]
    checkpoint = root / method / f"step-{budget['updates']:06d}"
    checkpoint_entry(checkpoint, config, method, passes)
    output = root / "member-a" / f"{method}-pass{passes}"
    if not output.exists():
        inference_export(checkpoint, output, config, method, passes)
    manifest = json_file(output / "export-manifest.json")
    if (manifest["source_checkpoint_manifest_sha256"] != sha256(checkpoint / "checkpoint.json")
            or any(sha256(output / name) != stats["sha256"] for name, stats in manifest["files"].items())):
        raise ValueError("Export differs from the audited checkpoint")
    archive = output.with_suffix(".tar.gz")
    temporary = archive.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz") as bundle:
        for name in sorted([*manifest["files"], "export-manifest.json"]):
            bundle.add(output / name, arcname=f"{output.name}/{name}", recursive=False)
    temporary.replace(archive)
    archive.with_suffix(".gz.sha256").write_text(f"{sha256(archive)}  {archive.name}\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("index", "package"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--method")
    parser.add_argument("--passes", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.action == "index":
        index_checkpoints(args.root, args.plan)
    elif args.method and args.passes:
        package(args.root, args.plan, args.method, args.passes)
    else:
        parser.error("Packaging requires a method and pass number")


if __name__ == "__main__":
    main()
