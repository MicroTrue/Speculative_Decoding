"""Freeze the full pilot and workload-interleaved five-pass B4 budgets."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from data.dataset_manifest import sha256
from distillation.b3c_validation import frozen_manifest, weight_cli
from distillation.kd_data import CachedKDCohort
from distillation.kd_student import LoRASettings
from distillation.kd_training import TrainingSettings, epoch_order
from distillation.kd_weights import MECHANISMS, WeightConfig
from distillation.sensitivity_weights import fit_statistics, percentiles
from distillation.supervision_sources import json_file, write_json
from models.prepare_models import MODEL_CONFIG


CAPACITY = 10
PASSES = (1, 3, 5)
SEED = 42


def interleave(rows, permutation, capacity):
    """Place one natural-workload example of each kind in every window."""
    capacities = [min(capacity, len(rows) - offset) for offset in range(0, len(rows), capacity)]
    parts = {name: [i for i in permutation if rows[i]["dataset"] == name]
             for name in ("retrieval", "pg19", "ultrachat")}
    total = len(capacities)
    if (set(permutation) != set(range(len(rows))) or len(permutation) != len(rows)
            or len(parts["pg19"]) < total or len(parts["ultrachat"]) < total
            or min(capacities) < 2 or sum(map(len, parts.values())) != len(rows)):
        raise ValueError("The workload mix cannot fill the proposed window capacities")
    windows = [[parts["pg19"][i], parts["ultrachat"][i]] for i in range(total)]
    extra_natural = parts["pg19"][total:] + parts["ultrachat"][total:]
    for i in extra_natural:
        available = (j for j in range(total) if len(windows[j]) < capacities[j])
        window = min(available, key=lambda j: (sum(len(rows[k]["positions"]) for k in windows[j]), j))
        windows[window].append(i)
    retrieval = iter(parts["retrieval"])
    rank = {i: j for j, i in enumerate(permutation)}
    for limit, window in zip(capacities, windows):
        window.extend(next(retrieval) for _ in range(limit - len(window)))
        window.sort(key=rank.__getitem__)
    return [i for window in windows for i in window]


def context_label(row):
    value = row["context_category"]
    return "–".join(map(str, value)) if isinstance(value, list) else str(value)


def group_summary(index, offsets, features, field):
    groups = defaultdict(list)
    for i, row in enumerate(index):
        groups[field(row)].append(i)
    output = {}
    for key, ids in sorted(groups.items()):
        positions = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in ids])
        output[key] = {"examples": len(ids), "source_groups": len({index[i]["group_id"] for i in ids}),
                       "input_tokens": sum(index[i]["positions"][-1] for i in ids),
                       "supervised_positions": len(positions),
                       "per_example_supervision": percentiles([len(index[i]["positions"]) for i in ids]),
                       **{name: percentiles(values[positions]) for name, values in features.items()}}
    return output


def plans_for(cohort, alpha):
    configs = {
        name: WeightConfig(name, alpha=alpha if name in {"M3", "M3-Random"} else None,
                           match_added_mass=name in {"M4", "M5", "M-Entropy"}, sensitivity_alpha=alpha)
        for name in MECHANISMS
    }
    plans = {name: cohort.dataset(config).plan for name, config in configs.items()}
    np.testing.assert_array_equal(np.sort(plans["M3"].values), np.sort(plans["M3-Random"].values))
    for name in ("M4", "M5", "M-Entropy"):
        np.testing.assert_allclose(plans[name].statistics["added_weight"], plans["M3"].statistics["added_weight"],
                                   atol=1e-10, rtol=0)
    return plans


def summarize_plan(plan, cohort):
    allocations = {}
    for group in sorted(set(cohort.contexts)):
        selected = plan.values[cohort.contexts == group]
        allocations[group] = {"positions": len(selected), "weight": float(selected.sum()),
                              "total_share": float(selected.sum() / plan.values.sum()),
                              "added_weight": float((selected - 1).sum())}
    return {"configuration": asdict(plan.config), "cli": weight_cli(plan.config), "effective_alpha": plan.alpha,
            "weights_sha256": hashlib.sha256(plan.values.astype("<f8", copy=False).tobytes()).hexdigest(),
            **plan.statistics, "context_allocation": allocations}


def describe_windows(cohort, orders, plans):
    windows = []
    for epoch, order in enumerate(orders, start=1):
        for offset in range(0, len(order), CAPACITY):
            indices = order[offset:offset + CAPACITY]
            datasets = Counter(cohort.index[i]["dataset"] for i in indices)
            supervision = Counter()
            for i in indices:
                supervision[cohort.index[i]["dataset"]] += len(cohort.index[i]["positions"])
            masses = {alpha: {name: sum(float(plan.values[cohort.offsets[i]:cohort.offsets[i+1]].sum(dtype=np.float32))
                                        for i in indices) for name, plan in methods.items()}
                      for alpha, methods in plans.items()}
            windows.append({"pass": epoch, "update": len(windows) + 1, "examples": len(indices), "indices": indices,
                            "dataset_examples": dict(datasets), "dataset_supervised": dict(supervision),
                            "input_tokens": sum(cohort.index[i]["positions"][-1] for i in indices),
                            "supervised_positions": sum(supervision.values()), "weight_denominators_fp32": masses})
    return windows


def window_diagnostics(windows):
    counts = [w["supervised_positions"] for w in windows]
    shares = [w["dataset_supervised"].get("retrieval", 0) / n for w, n in zip(windows, counts)]
    return {"retrieval_only_windows": sum(set(w["dataset_examples"]) == {"retrieval"} for w in windows),
            "all_three_windows": sum(len(w["dataset_examples"]) == 3 for w in windows),
            "min_supervised": min(counts), "max_supervised": max(counts),
            "mean_retrieval_supervised_share_across_windows": float(np.mean(shares)),
            "maximum_retrieval_supervised_share_in_window": max(shares),
            "global_retrieval_supervision_share": sum(w["dataset_supervised"].get("retrieval", 0) for w in windows) / sum(counts)}


def initial_fingerprint(path):
    digest = hashlib.sha256()
    for name, value in sorted(load_file(path).items()):
        digest.update(name.encode() + b"\0")
        digest.update(str(tuple(value.shape)).encode() + b"\0")
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def run(args):
    cohort = CachedKDCohort.from_profile(args.raw_dir, "pilot", args.statistics)
    fit = json_file(args.raw_dir / "b2b/fit/normalization.json")
    reproduced = fit_statistics(cohort.index, fit["epsilon"])
    if fit["training_sources"] != cohort.sources or any(fit[key] != value for key, value in reproduced.items()):
        raise ValueError("Frozen sensitivity fit does not reproduce on the full training pilot")
    dataset = cohort.dataset()
    recipes = Counter()
    for i, row in enumerate(cohort.index):
        sample = dataset[i]
        recipes[row["dataset"]] += len(sample.positions)
        if len(sample.input_ids) != row["positions"][-1] or sample.group_id != row["group_id"]:
            raise ValueError("Training payload does not match frozen index")
    if len(dataset) != 117 or recipes != {"retrieval": 510, "pg19": 3200, "ultrachat": 3733}:
        raise ValueError("The loaded cache differs from the expected full pilot")

    pair = json_file(MODEL_CONFIG)
    frozen = frozen_manifest(cohort, args.statistics, {row["sample_id"] for row in cohort.index})
    for record, row in zip(frozen["rows"], cohort.index):
        record.update(context_category=row["context_category"], dependency_distance=row["dependency_distance"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "cohort.json", frozen)

    indices = list(range(len(cohort.index)))
    natural = [epoch_order(indices, SEED, epoch) for epoch in range(max(PASSES))]
    selected = [interleave(cohort.index, order, CAPACITY) for order in natural]
    per_pass = (len(indices) + CAPACITY - 1) // CAPACITY
    order = {"cohort_sha256": sha256(args.output / "cohort.json"), "sample_ids": [r["sample_id"] for r in cohort.index],
             "seed": SEED, "microbatch_size": 1, "accumulation_steps": CAPACITY, "orders": selected}
    write_json(args.output / "order.json", order)
    plans = {str(alpha): plans_for(cohort, alpha) for alpha in (1.0, 0.5)}
    natural_windows = describe_windows(cohort, natural, plans)
    windows = describe_windows(cohort, selected, plans)
    for start in range(0, len(windows), per_pass):
        if len({i for w in windows[start:start + per_pass] for i in w["indices"]}) != len(indices):
            raise ValueError("Frozen optimizer windows changed training exposure")
    write_json(args.output / "windows.json", {
        "natural": {"diagnostics": window_diagnostics(natural_windows), "windows": natural_windows},
        "interleaved": {"diagnostics": window_diagnostics(windows), "windows": windows},
    })

    features = {"raw_sensitivity": cohort.raw, "frozen_draft_kl": cohort.mismatch,
                "teacher_entropy": np.concatenate([r["teacher_entropy"] for r in cohort.index])}
    breakdown = {
        "dataset": lambda row: row["dataset"], "source_group": lambda row: f"{row['dataset']}/{row['group_id']}",
        "context": lambda row: f"{row['dataset']}/{context_label(row)}",
        "dependency_distance": lambda row: str(row["dependency_distance"]),
        "supervised_tokens_per_example": lambda row: str(len(row["positions"])),
    }
    write_json(args.output / "training-mixture.json", {key: group_summary(cohort.index, cohort.offsets, features, field)
                                                       for key, field in breakdown.items()})
    budgets = {str(passes): {"updates": passes * per_pass,
                             "examples": sum(w["examples"] for w in windows[:passes * per_pass]),
                             "processed_input_tokens": sum(w["input_tokens"] for w in windows[:passes * per_pass]),
                             "supervised_positions": sum(w["supervised_positions"] for w in windows[:passes * per_pass])}
               for passes in PASSES}
    settings = TrainingSettings(max(PASSES) * per_pass, accumulation_steps=CAPACITY, gradient_checkpointing=True)
    write_json(args.output / "experiments.json", {
        "status": "prepared_only", "models": pair, "precision": "float32", "optimizer": "AdamW",
        "deterministic": True, "training": asdict(settings), "lora": asdict(LoRASettings()),
        "normalization": {"method": "global_linear_p95", "sensitivity_sha256": cohort.normalization_sha256,
                          "sensitivity_p95": fit["groups"]["all"]["raw"]["p95"],
                          "mismatch_p95": cohort.mismatch_fit["groups"]["all"]["raw"]["p95"],
                          "teacher_entropy_p95": plans["1.0"]["M-Entropy"].entropy_fit["groups"]["all"]["raw"]["p95"],
                          "epsilon": fit["epsilon"], "fit_split": "train", "positions": len(cohort.raw),
                          "random_seed": cohort.random_seed},
        "order_sha256": sha256(args.output / "order.json"), "cohort_sha256": order["cohort_sha256"],
        "initial_adapter": {"path": args.initial_adapter.as_posix(), "sha256": sha256(args.initial_adapter),
                            "tensor_sha256": initial_fingerprint(args.initial_adapter)},
        "scheduled_checkpoints": budgets, "primary_alpha": 1.0, "conservative_alpha": 0.5,
        "M0": {"evaluation_only": True, "model": pair["draft"]},
        "weightings": {alpha: {name: summarize_plan(plan, cohort) for name, plan in methods.items()}
                       for alpha, methods in plans.items()},
    })
    print(budgets, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--statistics", type=Path, default=Path("results/summaries/b2c-statistics.json"))
    parser.add_argument("--initial-adapter", type=Path, default=Path("checkpoints/b3c-validation/initial.safetensors"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
