"""Freeze B5 primary weights, matched optimizer windows and validation protocol."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data.b5a1_integrity import WORKLOADS
from data.dataset_manifest import sha256
from distillation.kd_data import CachedKDCohort
from distillation.kd_student import LoRASettings, initialization_id, load_draft, lora_student, save_initial_adapter
from distillation.kd_training import TrainingSettings, epoch_order
from distillation.kd_weights import WeightConfig, fit_feature, summarize_weights
from distillation.prepare_b4a import CAPACITY, SEED, describe_windows, summarize_plan
from distillation.sensitivity_weights import (
    PRIMARY, dependency_weights, fit_statistics, labels_and_scores, normalize, percentiles, permutation_index,
)
from distillation.supervision_cache import open_cache
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, load_sources, write_json
from distillation.train_cached_kd import cache_fingerprint
from models.prepare_models import MODEL_CONFIG, ROOT


METHODS = ("M2", "M3", "M3-Random", "M-Entropy")
PASSES = (1, 2, 3)
DIAGNOSTIC = "M3-Workload-P95-diagnostic"
FROZEN_B5_ROOT = Path("data/processed/b5a1")


def score_dirs(supervision, split):
    return [Path(supervision) / "scores" / split / name for name in WORKLOADS]


def weight_configs():
    return {name: WeightConfig(name, alpha=1.0 if name in ("M3", "M3-Random") else None,
                               match_added_mass=name == "M-Entropy") for name in METHODS}


def scaled_interleave(rows, permutation, capacity):
    """Maximize mixed windows, then three-workload windows, for the B5 mix."""
    if len(permutation) != len(rows) or set(permutation) != set(range(len(rows))) or len(rows) % capacity:
        raise ValueError("The B5 order needs full windows and each sample exactly once")
    parts = {name: [i for i in permutation if rows[i]["dataset"] == name] for name in WORKLOADS}
    count = len(rows) // capacity
    pg, chat = len(parts["pg19"]), len(parts["ultrachat"])
    retrieval = len(parts["retrieval"])
    if (capacity < 3 or not (0 < pg <= count and 0 < chat <= count) or retrieval < count
            or pg + chat < count or sum(map(len, parts.values())) != len(rows)):
        raise ValueError("Unexpected B5 mix for the mixed-window scheduler")
    rank = {i: j for j, i in enumerate(permutation)}
    first = parts["pg19"][:count - chat]
    second = parts["ultrachat"][:count - pg]
    both = list(zip(parts["pg19"][count - chat:], parts["ultrachat"][count - pg:]))
    # Spread the three recipes across each pass, then preserve seeded within-window order.
    recipes = [[i] for i in first + second] + [list(x) for x in both]
    recipes.sort(key=lambda window: min(rank[i] for i in window))
    shuffled = iter(parts["retrieval"])
    order = []
    for recipe in recipes:
        recipe.extend(next(shuffled) for _ in range(capacity - len(recipe)))
        order.extend(sorted(recipe, key=rank.__getitem__))
    if sorted(order) != list(range(len(rows))):
        raise ValueError("The interleaving changed the example exposure")
    return order


def validate_supervision(supervision):
    supervision = Path(supervision)
    audit = json_file(supervision / "audit.json")
    verified = json_file(supervision / "validation.json")
    cache = supervision / "cache"
    if (audit["cache_positions"] != 49987 or audit["cache_shards"] != 1080 or audit["validation_dense_shards"] != 0
            or verified["examples"] != 1080 or verified["positions"] != 49987
            or sha256(cache / "spec.json") != audit["cache_spec_sha256"]
            or not sha256(cache / "manifest.json") == audit["cache_manifest_sha256"] == verified["manifest_sha256"]):
        raise ValueError("B5-A2 cache audit or manifests differ from the verified release")
    pair = json_file(MODEL_CONFIG)
    records = {}
    for split, budget in (("train", (1080, 49987, 226)), ("validation", (521, 57373, 140))):
        runs = score_dirs(supervision, split)
        for name, run in zip(WORKLOADS, runs):
            if sha256(run / "summary.json") != audit["score_artifacts"][f"{split}/{name}"]:
                raise ValueError(f"Score summary differs from B5-A2: {split}/{name}")
        identity, sources, examples = load_sources(runs, DEFAULT_WINDOW)
        index = [ex.index() for ex in examples]
        splits = {row["split"] for row in index}
        groups = {(row["dataset"], row["group_id"]) for row in index}
        if ((len(index), sum(len(r["positions"]) for r in index), len(groups)) != budget or splits != {split}
                or identity["model"] != pair["target"] or identity["tokenizer"] != pair["target"]
                or identity["attention_backend"] != "sdpa" or identity["vocabulary_size"] != 151936
                or any(ex.meta["tf32_enabled"] is not False or ex.meta["configuration"]["batch_size"] != 1 for ex in examples)):
            raise ValueError(f"Invalid B5 supervision identity or exposure: {split}")
        records[split] = identity, sources, index
    identity, sources, index = records["train"]
    spec, _ = open_cache(cache, identity, [s["dataset_manifest_sha256"] for s in sources])
    if (spec["dataset_sources"] != sources or spec["examples"] != [{"number": i, **r} for i, r in enumerate(index)]
            or records["validation"][0] != identity):
        raise ValueError("Score order, raw features or causal coordinates differ from the cache")
    held = records["validation"][2]
    if ({r["sample_id"] for r in index} & {r["sample_id"] for r in held}
            or {(r["dataset"], r["group_id"]) for r in index} & {(r["dataset"], r["group_id"]) for r in held}):
        raise ValueError("Source groups or sample IDs intersect train and validation")
    return records


def quantile_edges(raw, datasets):
    return {name: np.percentile(raw[datasets == name], (20, 40, 60, 80)).tolist() for name in WORKLOADS}


def weight_breakdown(cohort, plans, sensitivity_fit, workload_fit, validation_edges):
    raw, names, contexts, _ = labels_and_scores(cohort.index)
    entropy_fit = plans["M-Entropy"].entropy_fit
    entropy = np.array([v for row in cohort.index for v in row["teacher_entropy"]])
    extra = plans["M3"].statistics["added_weight"]
    diagnostic, clipped_diagnostic = normalize(raw, names, workload_fit, "dataset", "linear", 95)
    diagnostic_alpha = extra / float(diagnostic.sum())
    diagnostic_weights = dependency_weights(diagnostic, diagnostic_alpha)
    clipped = normalize(raw, names, sensitivity_fit, "global", "linear", 95)[1]
    clipped_entropy = normalize(entropy, names, entropy_fit, "global", "linear", 95)[1]
    clips = {"M2": np.zeros(len(raw), dtype=bool), "M3": clipped, "M3-Random": clipped[cohort.permutation],
             "M-Entropy": clipped_entropy, DIAGNOSTIC: clipped_diagnostic}
    values = {**{name: plan.values for name, plan in plans.items()}, DIAGNOSTIC: diagnostic_weights}
    np.testing.assert_allclose(extra, float((diagnostic_weights - 1).sum()), rtol=0, atol=1e-10)
    quintiles = np.empty(len(raw), dtype=int)
    for name, edges in validation_edges.items():
        mask = names == name
        quintiles[mask] = np.searchsorted(edges, raw[mask], side="left") + 1
    source_groups = np.array([f"{r['dataset']}/{r['group_id']}" for r in cohort.index for _ in r["positions"]])
    categories = {"workload": names, "context": np.char.add(np.char.add(names, "/"), contexts),
                  "quintile": np.char.add("Q", quintiles.astype(str)),
                  "workload_quintile": np.char.add(np.char.add(names, "/Q"), quintiles.astype(str)), "source_group": source_groups}
    analysis = {}
    for name, weights in values.items():
        alpha = diagnostic_alpha if name == DIAGNOSTIC else plans[name].alpha
        added = weights - 1
        mass = float(added.sum())
        def cells(mask):
            size = int(mask.sum())
            if not size:
                return {"positions": 0, "weight": 0.0, "added_weight": 0.0, "total_share": 0.0, "added_share": 0.0 if mass else None}
            total, plus = float(weights[mask].sum()), float(added[mask].sum())
            return {"positions": size, "weight": total, "added_weight": plus, "mean_added_weight": plus / size,
                    "total_share": total / float(weights.sum()), "added_share": plus / mass if mass else None,
                    "clipped_fraction": float(clips[name][mask].mean()), "near_unit_fraction": float(np.mean(weights[mask] <= 1.01)),
                    "at_cap_fraction": float(np.mean(weights[mask] == 1 + alpha)) if alpha else None}
        allocations = {field: {str(label): cells(labels == label) for label in np.unique(labels)} for field, labels in categories.items()}
        for workload in WORKLOADS:
            for q in range(1, 6):
                key = f"{workload}/Q{q}"
                allocations["workload_quintile"].setdefault(key, cells((names == workload) & (quintiles == q)))
        groups = allocations["source_group"]
        shares = sorted((r["total_share"] for r in groups.values()), reverse=True)
        added_shares = sorted((r["added_share"] for r in groups.values()), reverse=True) if mass else []
        analysis[name] = {**summarize_weights(weights, names), "alpha": alpha, "weight_quantiles": percentiles(weights),
                          "weight_mean": float(weights.mean()), "weight_std": float(weights.std()),
                          "global": cells(np.ones(len(raw), dtype=bool)), "allocations": allocations,
                          "source_group_concentration": {"groups": len(groups), "largest_total_share": shares[0],
                              "top10_total_share": sum(shares[:10]), "total_hhi": sum(x*x for x in shares),
                              "largest_added_share": added_shares[0] if mass else None,
                              "top10_added_share": sum(added_shares[:10]) if mass else None,
                              "added_hhi": sum(x*x for x in added_shares) if mass else None}}
    return analysis, diagnostic_weights


def frozen_validation(records, edges):
    identity, sources, index = records["validation"]
    split = json_file(FROZEN_B5_ROOT / "validation.json")
    old = ROOT / "data/processed/b4a-validation-final/validation.json"
    counts = defaultdict(Counter)
    for r in index:
        for q in np.searchsorted(edges[r["dataset"]], r["sensitivity"], side="left") + 1:
            counts[r["dataset"]][f"Q{q}"] += 1
    return {"split": "validation", "frozen_validation_sha256": sha256(FROZEN_B5_ROOT / "validation.json"),
            "historical_b4_validation_sha256": sha256(old), "datasets": {name: {key: data[key] for key in
                  ("manifest", "manifest_sha256", "payload_sha256", "examples", "independent_groups", "supervised_positions")}
                  for name, data in split["datasets"].items()}, "score_configuration": identity, "score_sources": sources,
            "raw_training_quintile_edges": edges, "ties": "value equal to boundary stays in the lower bin",
            "percentile_method": "numpy linear", "validation_bin_positions": {n: {f"Q{q}": counts[n][f"Q{q}"] for q in range(1, 6)} for n in WORKLOADS},
            "primary_checkpoint_pass": 3, "trajectory_passes": list(PASSES), "M0": "pinned unadapted draft", "primary_pairs":
                [["M2", "M0"], ["M3", "M2"], ["M3", "M3-Random"], ["M3", "M-Entropy"]],
            "sensitivity_interaction": {"candidate": "M3", "control": "M2", "contrast": "Q5 minus Q1"},
            "required_strata": ["all", "source workload", "natural text only (PG-19 and UltraChat)", "PG-19 4096", "PG-19 8192",
                                 "retrieval evidence distance", "sensitivity quintile within workload", "UltraChat short-context categories"],
            "bootstrap": {"unit": "source group", "draws": 2000, "seed": 42, "confidence_level": 0.95,
                          "paired": True, "stratified_by_workload": True, "report_token_weighted_and_group_balanced": True},
            "scoring": {"precision": "float32", "tf32": False, "attention": "sdpa", "batch_size": 1,
                        "teacher_forced": True, "reuse_teacher_within_example": True, "metrics": ["kl", "tv", "top1", "teacher_top1_probability", "reference_top1"]}}


def smoke_order(rows, order):
    longest = sorted(range(len(rows)), key=lambda i: (-rows[i]["positions"][-1], -len(rows[i]["positions"]), i))
    cover = [next(i for i in longest if rows[i]["dataset"] == name) for name in WORKLOADS]
    window = cover + [i for i in longest if i not in cover and rows[i]["dataset"] == "retrieval"][:CAPACITY - len(cover)]
    chosen = set(window)
    return [window + [i for i in order["orders"][0] if i not in chosen], *order["orders"][1:]]


def prepare(supervision, output):
    records = validate_supervision(supervision)
    identity, sources, index = records["train"]
    fit = fit_statistics(index)
    raw, datasets, contexts, _ = labels_and_scores(index)
    edges = quantile_edges(raw, datasets)
    control = output / "random-control"
    control.mkdir()
    normalization = output / "normalization.json"
    write_json(normalization, {"schema_version": 1, "fit_split": "train", "score_configuration": identity,
                               "training_sources": sources, "fit_mixture": "one weight per B5 training position", **fit})
    sensitivity = normalize(raw, datasets, fit, "global", "linear", 95)[0]
    write_json(control / "positions.json", index)
    permutation = permutation_index(datasets, contexts, SEED)
    np.savez(control / "weights.npz", **{PRIMARY: sensitivity, "random_permutation": permutation})
    write_json(control / "weights.json", {"score_configuration": identity, "sources": sources, "primary": PRIMARY,
          "normalization_sha256": sha256(normalization), "random": {"seed": SEED},
          "artifacts": {name: sha256(control / name) for name in ("positions.json", "weights.npz")}})
    cohort = CachedKDCohort(supervision / "cache", score_dirs(supervision, "train"), normalization, random_dir=control)
    plans = {name: cohort.dataset(config).plan for name, config in weight_configs().items()}
    for name in WORKLOADS:
        for category in np.unique(contexts[datasets == name]):
            mask = (datasets == name) & (contexts == category)
            np.testing.assert_array_equal(np.sort(plans["M3"].values[mask]), np.sort(plans["M3-Random"].values[mask]))
    np.testing.assert_allclose(plans["M3"].statistics["added_weight"], plans["M-Entropy"].statistics["added_weight"], rtol=0, atol=1e-10)
    analysis, diagnostic = weight_breakdown(cohort, plans, fit, fit, edges)
    np.savez_compressed(output / "primary-weights.npz", **{name: plan.values for name, plan in plans.items()})
    np.save(output / "diagnostic-workload-p95.npy", diagnostic, allow_pickle=False)
    b4 = json_file(ROOT / "configs/b4/full-pilot/experiments.json")
    write_json(output / "weight-analysis.json", {"positions": len(raw), "sensitivity_fit": fit,
               "teacher_entropy_fit": fit_feature(index, "teacher_entropy"), "raw_sensitivity_quintiles": edges,
               "near_unit_threshold": 1.01, "clipping_definition": "raw feature strictly exceeds its P95 denominator",
               "plans": analysis, "random_changed_fraction": float(np.mean(plans["M3"].values != plans["M3-Random"].values)),
               "B4_reference": {"normalization": b4["normalization"], "plans": {name: b4["weightings"]["1.0"][name] for name in METHODS}}})

    dataset = cohort.dataset()
    # Validate the actual lazy KD path across every complete example; arrays are mmap'd one at a time.
    for i, row in enumerate(dataset.index):
        checked = dataset[i]
        if len(checked.input_ids) != row["positions"][-1] or checked.group_id != row["group_id"] or len(checked.positions) != len(row["positions"]):
            raise ValueError(f"Trainer inputs differ from the frozen example: {row['sample_id']}")
    rows = [{**{key: row[key] for key in ("dataset", "sample_id", "group_id", "positions", "reference_ids", "context_category", "dependency_distance")},
             "context_tokens": row["context_tokens"], "input_tokens": row["positions"][-1]} for row in index]
    write_json(output / "cohort.json", {"profile": "b5", "data_sources": sources, "teacher_cache": cache_fingerprint(cohort),
               "sensitivity_sha256": sha256(normalization), "b2c_statistics_sha256": None, "rows": rows})
    ids = list(range(len(rows)))
    orders = [scaled_interleave(rows, epoch_order(ids, SEED, p), CAPACITY) for p in range(max(PASSES))]
    order = {"cohort_sha256": sha256(output / "cohort.json"), "sample_ids": [r["sample_id"] for r in rows],
             "seed": SEED, "microbatch_size": 1, "accumulation_steps": CAPACITY, "orders": orders}
    write_json(output / "order.json", order)
    probe_orders = smoke_order(rows, order)
    write_json(output / "smoke-order.json", {**order, "orders": probe_orders})
    windows = describe_windows(cohort, orders, {"1.0": plans})
    smoke = describe_windows(cohort, probe_orders[:1], {"1.0": plans})[0]
    for w in [*windows, smoke]:
        w["max_example_input_tokens"] = max(rows[i]["input_tokens"] for i in w["indices"])
        w["causal_attention_pairs"] = sum(rows[i]["input_tokens"] * (rows[i]["input_tokens"] + 1) // 2 for i in w["indices"])
    write_json(output / "windows.json", {"interleaved": {"windows": windows}, "smoke_window": smoke})
    per = len(rows) // CAPACITY
    budgets = {str(p): {"updates": p * per, "examples": p * len(rows),
                        "processed_input_tokens": sum(w["input_tokens"] for w in windows[:p * per]),
                        "supervised_positions": sum(w["supervised_positions"] for w in windows[:p * per])} for p in PASSES}
    if any(sum(len(w["dataset_examples"]) == 3 for w in windows[(p - 1)*per:p*per]) != 57 for p in PASSES):
        raise ValueError("A frozen pass has a nonoptimal mix of natural workloads")

    pair = json_file(MODEL_CONFIG)
    lora = LoRASettings()
    student = lora_student(load_draft(pair["draft"]), pair["draft"], lora, SEED, gradient_checkpointing=True)
    initial = output / "initial.safetensors"
    save_initial_adapter(student, initial)
    fingerprint = initialization_id(student)
    if fingerprint != b4["initial_adapter"]["tensor_sha256"]:
        raise ValueError("Fresh seeded initialization differs from the original untrained fingerprint")
    settings = TrainingSettings(max(PASSES) * per, accumulation_steps=CAPACITY, gradient_checkpointing=True,
                                trace_updates=True, profile_compute=True)
    write_json(output / "validation.json", frozen_validation(records, edges))
    write_json(output / "experiments.json", {"phase": "B5", "status": "prepared_only", "models": pair, "precision": "float32",
             "optimizer": "AdamW", "deterministic": True, "training": asdict(settings),
             "lora": {**asdict(lora), "target_modules": list(lora.target_modules)}, "cache": cache_fingerprint(cohort),
             "initial_adapter": {"path": initial.name, "sha256": sha256(initial), "tensor_sha256": fingerprint},
             "cohort_sha256": order["cohort_sha256"], "order_sha256": sha256(output / "order.json"),
             "scheduled_checkpoints": budgets, "methods": list(METHODS), "weightings": {"1.0": {name: summarize_plan(plan, cohort) for name, plan in plans.items()}},
             "input_fingerprints": {name: sha256(output / name) for name in ("normalization.json", "windows.json", "validation.json",
              "primary-weights.npz", "diagnostic-workload-p95.npy", "smoke-order.json", "random-control/weights.json")}})
    generation = json_file(FROZEN_B5_ROOT / "member-a.json")
    write_json(output / "member-a.json", {"models": pair, "adapter_loader": "evaluation.adapters.load_adapter",
              "adapter_files": ["adapter_config.json", "adapter_model.safetensors", "handoff.json"],
              "resume_state": "trainer_state.pt stays with production checkpoints on the training host",
              "training_experiment_sha256": sha256(output / "experiments.json"),
              "validation_analysis_sha256": sha256(output / "validation.json"),
              "generation_manifest": (FROZEN_B5_ROOT / "member-a.json").as_posix(),
              "generation_manifest_sha256": sha256(FROZEN_B5_ROOT / "member-a.json"), "generation": generation["datasets"],
              "methods": list(METHODS), "scheduled_checkpoints": budgets})
    print(f"Frozen common initialization {fingerprint}, {budgets}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervision-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".b5a3-", dir=args.output.parent) as temp:
        stage = Path(temp) / "plan"
        stage.mkdir()
        prepare(args.supervision_root, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
