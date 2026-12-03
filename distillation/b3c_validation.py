"""Freeze, run, and audit the bounded B3-C real-model smoke suite."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from data.dataset_manifest import sha256
from distillation.kd_data import CachedKDCohort
from distillation.kd_student import LoRASettings, initialization_id, load_draft, lora_student, save_initial_adapter
from distillation.kd_training import TrainingSettings, epoch_order
from distillation.kd_weights import WeightConfig
from distillation.supervision_sources import json_file, json_lines, write_json
from distillation.train_cached_kd import cache_fingerprint
from models.prepare_models import MODEL_CONFIG


# The directly compared smokes span three passes. Each alternative exercises one full pass.
SMOKES = {
    "m2": (WeightConfig("M2"), 6, 3),
    "m3-zero": (WeightConfig("M3", alpha=0.0), 6, 3),
    "m3": (WeightConfig("M3", alpha=0.5), 6, 3),
    "m3-random": (WeightConfig("M3-Random", match_added_mass=True, sensitivity_alpha=0.5), 1, 6),
    "m4": (WeightConfig("M4", match_added_mass=True, sensitivity_alpha=0.5), 1, 6),
    "m5": (WeightConfig("M5", match_added_mass=True, sensitivity_alpha=0.5), 1, 6),
    "m-entropy": (WeightConfig("M-Entropy", match_added_mass=True, sensitivity_alpha=0.5), 1, 6),
}


def frozen_manifest(cohort, statistics, sample_ids):
    rows = []
    for row in cohort.index:
        if row["sample_id"] in sample_ids:
            rows.append({**{key: row[key] for key in ("sample_id", "group_id", "dataset", "context_tokens",
                                                     "positions", "reference_ids")},
                         "input_tokens": row["positions"][-1]})
    return {"profile": "pilot", "data_sources": cohort.sources, "teacher_cache": cache_fingerprint(cohort),
            "sensitivity_sha256": cohort.normalization_sha256, "b2c_statistics_sha256": sha256(statistics), "rows": rows}


def order_and_budget(rows, updates, accumulation, seed=42):
    result = []
    indices = list(range(len(rows)))
    epoch = 0
    while len(result) < updates:
        order = epoch_order(indices, seed, epoch)
        for start in range(0, len(rows), accumulation):
            block = order[start:start + accumulation]
            result.append({"epoch": epoch, "indices": block, "sample_ids": [rows[i]["sample_id"] for i in block],
                           "input_tokens": sum(rows[i]["input_tokens"] for i in block),
                           "supervised_tokens": sum(len(rows[i]["positions"]) for i in block)})
            if len(result) == updates:
                break
        epoch += 1
    return result


def weight_cli(config):
    cli = ["--mechanism", config.mechanism]
    if config.alpha is not None:
        cli += ["--alpha", str(config.alpha)]
    if config.match_added_mass:
        cli += ["--match-added-mass", "--sensitivity-alpha", str(config.sensitivity_alpha)]
    return cli


def freeze(args):
    cohort = CachedKDCohort.from_profile(args.raw_dir, "pilot", args.statistics)
    selected, diagnostics = set(), []
    for name in ("retrieval", "pg19", "ultrachat"):
        rows = sorted((row for row in cohort.index if row["dataset"] == name),
                      key=lambda row: (row["context_tokens"], len(row["positions"]), row["sample_id"]))
        selected.update(row["sample_id"] for row in rows[:2])
        diagnostics.append(rows[0]["sample_id"])
    frozen = frozen_manifest(cohort, args.statistics, selected)
    ids = [row["sample_id"] for row in frozen["rows"]]
    # The B3-A alignment audit checked the last prediction coordinate for every frozen row.
    dataset = cohort.dataset(sample_ids=ids)
    sensitivity_rows = []
    for i, row in enumerate(frozen["rows"]):
        sample = dataset[i]
        if len(sample.input_ids) != row["input_tokens"]:
            raise ValueError("Frozen input length differs from the cache index")
        sensitivity_rows.append(sample.normalized_sensitivity)

    pair = json_file(MODEL_CONFIG)
    model = lora_student(load_draft(pair["draft"]), pair["draft"], LoRASettings(), 42)
    args.root.mkdir(parents=True, exist_ok=False)
    initial = args.root / "initial.safetensors"
    save_initial_adapter(model, initial)
    write_json(args.root / "cohort.json", frozen)
    plans = {}
    for name, (config, updates, accumulation) in SMOKES.items():
        planned = cohort.dataset(config, ids)
        values = planned.plan.values
        windows = order_and_budget(frozen["rows"], updates, accumulation)
        for window in windows:
            window["weight_denominator"] = sum(float(values[planned.offsets[i]:planned.offsets[i+1]].sum(dtype=np.float32))
                                               for i in window["indices"])
        plans[name] = {"settings": asdict(config), "effective_alpha": planned.plan.alpha,
                       "stats": planned.plan.statistics, "accumulation_steps": accumulation, "windows": windows}
    base = plans["m3"]["stats"]["added_weight"]
    for name in ("m3-random", "m4", "m5", "m-entropy"):
        np.testing.assert_allclose(plans[name]["stats"]["added_weight"], base, atol=1e-10, rtol=0)
    normalized = np.concatenate(sensitivity_rows)
    np.testing.assert_array_equal(cohort.dataset(WeightConfig("M3", alpha=0.5), ids).plan.values,
                                  dataset.plan.values + 0.5 * normalized)
    control = cohort.dataset(SMOKES["m3-random"][0], ids).plan.values
    sensitivity = cohort.dataset(SMOKES["m3"][0], ids).plan.values
    np.testing.assert_allclose(np.sort(control), np.sort(sensitivity), atol=1e-12, rtol=0)
    if np.allclose(control, sensitivity, atol=1e-12, rtol=0):
        raise ValueError("Random control did not change assignments on the selected cohort")
    write_json(args.root / "plan.json", {"initialization_id": initialization_id(model), "initial_adapter_sha256": sha256(initial),
                                        "cohort_sha256": sha256(args.root / "cohort.json"), "diagnostic_sample_ids": diagnostics,
                                        "random_seed": cohort.random_seed, "experiments": plans})
    print(f"Frozen six-row cohort and common adapter in {args.root}", flush=True)


def run_smoke(args, label):
    cohort_manifest = args.root / "cohort.json"
    initial = args.root / "initial.safetensors"
    plan = json_file(args.root / "plan.json")
    if sha256(cohort_manifest) != plan["cohort_sha256"] or sha256(initial) != plan["initial_adapter_sha256"]:
        raise ValueError("Frozen B3-C input fingerprints differ")
    config, updates, accumulation = SMOKES["m2" if label == "resume" else label]
    common = ["--profile", "pilot", "--raw-dir", str(args.raw_dir), "--b2c-statistics", str(args.statistics),
              "--cohort-manifest", str(cohort_manifest), "--initial-adapter", str(initial), "--device", args.device,
              "--source-commit", args.source_commit, "--gradient-checkpointing", "--deterministic", "--trace-updates",
              "--max-updates", str(updates), "--accumulation-steps", str(accumulation), "--output-dir", str(args.root / label)]
    if label in ("m2", "m3-zero", "m3", "resume"):
        for sample in plan["diagnostic_sample_ids"]:
            common += ["--diagnostic-sample-id", sample]
    if label == "m2":
        common += ["--save-every", "3", "--verify-reload"]
    elif label == "m3":
        common += ["--verify-reload"]
    elif label == "resume":
        common += ["--resume", str(args.root / "m2" / "step-000003")]
    subprocess.run([sys.executable, "-m", "distillation.train_cached_kd", *common, *weight_cli(config)], check=True)


def exact_state(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact_state(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(exact_state(a, b) for a, b in zip(left, right))
    return left == right


def audit(args):
    plan = json_file(args.root / "plan.json")
    runs, metrics = {}, {}
    for label in (*SMOKES, "resume"):
        directory = args.root / label
        data = json_file(directory / "summary.json")
        provenance = json_file(directory / "run.json")
        rows = json_lines(directory / "metrics.jsonl")
        definition = plan["experiments"]["m2" if label == "resume" else label]
        windows = definition["windows"][3:] if label == "resume" else definition["windows"]
        if (provenance["initialization_id"] != plan["initialization_id"]
                or provenance["initial_adapter_sha256"] != plan["initial_adapter_sha256"]
                or provenance["weight_statistics"] != definition["stats"]
                or provenance["weighting"]["effective_alpha"] != definition["effective_alpha"]
                or not data["adapter_changed"] or not data["frozen_unchanged"] or data["nonfinite_events"]
                or len(rows) != len(windows) or data["updates"] != len(definition["windows"])):
            raise ValueError(f"Training invariants failed for {label}")
        for row, window in zip(rows, windows):
            if (row["event"] != "update" or row["sample_indices"] != window["indices"]
                    or row["input_tokens"] != window["input_tokens"] or row["supervised_tokens"] != window["supervised_tokens"]
                    or not np.isclose(row["weight_denominator"], window["weight_denominator"], atol=1e-4, rtol=1e-7)
                    or not 0 < row["gradient_norm"] < float("inf")):
                raise ValueError(f"Optimizer window diverged from the frozen budget for {label}")
        seconds = sum(row["wall_seconds"] for row in rows)
        runs[label] = {"summary": data, "actual_updates": len(rows), "actual_examples": sum(row["examples"] for row in rows),
                       "actual_input_tokens": sum(row["input_tokens"] for row in rows),
                       "actual_supervised_tokens": sum(row["supervised_tokens"] for row in rows),
                       "window_seconds": seconds, "window_gpu_hours": seconds / 3600,
                       "cache_read_seconds": sum(row["cache_read_seconds"] for row in rows),
                       "input_tokens_per_second": sum(row["input_tokens"] for row in rows) / seconds,
                       "supervised_tokens_per_second": sum(row["supervised_tokens"] for row in rows) / seconds,
                       "gradient_norm_min": min(row["gradient_norm"] for row in rows),
                       "gradient_norm_max": max(row["gradient_norm"] for row in rows),
                       "peak_allocated_bytes": max(row["peak_gpu_allocated_bytes"] for row in rows),
                       "peak_reserved_bytes": max(row["peak_gpu_reserved_bytes"] for row in rows)}
        metrics[label] = rows

    def compare(left, right, initial_step=0):
        pairs = list(zip(metrics[left][initial_step:], metrics[right]))
        deltas = {name: max(abs(a[name] - b[name]) for a, b in pairs) for name in
                  ("weighted_kd", "unweighted_kd", "weight_denominator", "gradient_norm", "learning_rate")}
        probes = [float(np.max(np.abs(np.array(a["clipped_gradient_probes"][name]) - b["clipped_gradient_probes"][name])))
                  for a, b in pairs for name in a["clipped_gradient_probes"]]
        exact_updates = all(a["adapter_sha256"] == b["adapter_sha256"] for a, b in pairs)
        tolerance = 1e-6
        if max(*deltas.values(), *probes) > tolerance or not exact_updates:
            raise ValueError(f"Equivalence gate failed for {left} and {right}")
        left_path = args.root / left / "step-000006"
        right_path = args.root / right / "step-000006"
        final = exact_state(load_file(left_path / "adapter_model.safetensors"), load_file(right_path / "adapter_model.safetensors"))
        a = torch.load(left_path / "trainer_state.pt", map_location="cpu", weights_only=True)
        b = torch.load(right_path / "trainer_state.pt", map_location="cpu", weights_only=True)
        tracked = ("updates", "epoch", "offset", "examples", "input_tokens", "supervised_tokens", "exposure")
        if not final or any(a["state"][key] != b["state"][key] for key in tracked):
            raise ValueError(f"Final adapter or budget differs for {left} and {right}")
        for key in ("optimizer", "scheduler", "torch_rng", "python_rng", "cuda_rng"):
            if not exact_state(a[key], b[key]):
                raise ValueError(f"Final {key} differs for {left} and {right}")
        return {"absolute_tolerance": tolerance, "max_update_deltas": deltas, "max_gradient_probe_delta": max(probes),
                "final_adapter_exact": final, "all_adapter_updates_exact": exact_updates,
                "optimizer_scheduler_rng_exact": True, "budget_and_cursor_exact": True}

    alpha_zero = compare("m2", "m3-zero")
    alpha_zero["initial_unweighted_kd_delta"] = abs(runs["m2"]["summary"]["initial_diagnostic"]["unweighted_kd"]
                                                  - runs["m3-zero"]["summary"]["initial_diagnostic"]["unweighted_kd"])
    if alpha_zero["initial_unweighted_kd_delta"] > alpha_zero["absolute_tolerance"]:
        raise ValueError("Initial M2 and M3 zero losses differ")
    weighted = runs["m3"]["summary"]["initial_diagnostic"]
    if not (abs(weighted["weighted_kd"] - weighted["unweighted_kd"]) > 1e-6
            and runs["m2"]["summary"]["reload_validation"] and runs["m3"]["summary"]["reload_validation"]):
        raise ValueError("Weighted objective or checkpoint reload check failed")
    write_json(args.root / "validation.json", {"alpha_zero": alpha_zero, "resume": compare("m2", "resume", 3), "runs": runs})
    print("All B3-C weighting, reload, alpha-zero and resumption gates passed", flush=True)


def prepare_b4(args):
    cohort = CachedKDCohort.from_profile(args.raw_dir, "pilot", args.statistics)
    ids = {row["sample_id"] for row in cohort.index if row["positions"][-1] <= 2304}
    manifest = frozen_manifest(cohort, args.statistics, ids)
    initial = json_file(args.root / "plan.json")
    rows = manifest["rows"]
    accumulation = 3
    updates = math.ceil(len(rows) / accumulation)
    plan = order_and_budget(rows, updates, accumulation)
    args.b4_output.mkdir(parents=True, exist_ok=False)
    write_json(args.b4_output / "cohort.json", manifest)
    shared = TrainingSettings(updates, accumulation_steps=accumulation, gradient_checkpointing=True)
    methods = {}
    ordered_ids = [row["sample_id"] for row in rows]
    for label in ("m2", "m3", "m3-random", "m4", "m5", "m-entropy"):
        config = SMOKES[label][0]
        weights = cohort.dataset(config, ordered_ids).plan
        methods[config.mechanism] = {"config": asdict(config), "effective_alpha": weights.alpha,
                                     "weight_statistics": weights.statistics, "cli": weight_cli(config)}
    write_json(args.b4_output / "experiments.json", {
        "status": "prepared_only", "profile": "pilot", "max_input_tokens": 2304,
        "cohort_sha256": sha256(args.b4_output / "cohort.json"),
        "initialization_id": initial["initialization_id"], "initial_adapter_sha256": initial["initial_adapter_sha256"],
        "optimizer": "AdamW", "training": asdict(shared), "precision": "float32", "lora": asdict(LoRASettings()),
        "budget": {"updates": updates, "examples": len(rows), "supervised_tokens": sum(x["supervised_tokens"] for x in plan),
                   "processed_input_tokens": sum(x["input_tokens"] for x in plan)},
        "ordered_windows": plan, "normalization": {"sensitivity": manifest["sensitivity_sha256"],
                                                   "mismatch_b2c": manifest["b2c_statistics_sha256"],
                                                   "entropy_fit_split": "selected_training_cohort"},
        "methods": methods,
    })
    print(f"Prepared six B4 configurations on {len(rows)} samples for {updates} updates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "audit", "prepare-b4"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--statistics", type=Path, default=Path("results/summaries/b2c-statistics.json"))
    parser.add_argument("--source-commit")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--only", choices=(*SMOKES, "resume"))
    parser.add_argument("--b4-output", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args)
    elif args.stage == "run":
        if not args.source_commit:
            parser.error("Run requires the local source commit")
        for label in [args.only] if args.only else [*SMOKES, "resume"]:
            run_smoke(args, label)
    elif args.stage == "audit":
        audit(args)
    else:
        if args.b4_output is None:
            parser.error("--b4-output is required for prepare-b4")
        prepare_b4(args)


if __name__ == "__main__":
    main()
