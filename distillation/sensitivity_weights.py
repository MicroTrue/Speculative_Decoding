"""Fit training-only sensitivity statistics and create reproducible KD weights."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from data.dataset_manifest import sha256
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, load_sources, write_json

PERCENTILES = (90, 95, 99)
ALPHAS = (0.0, 0.5, 1.0, 2.0, 4.0)
PRIMARY = "global_linear_p95"


def percentiles(values):
    values = np.asarray(values, dtype=np.float64)
    quantiles = np.percentile(values, [0, 50, 90, 95, 99, 100])
    return dict(zip(("min", "median", "p90", "p95", "p99", "max"), quantiles.tolist()))


def labels_and_scores(index):
    raw = np.array([score for row in index for score in row["sensitivity"]], dtype=np.float64)
    dataset = np.array([row["dataset"] for row in index for _ in row["positions"]])
    context = np.array([str(row["context_category"]) for row in index for _ in row["positions"]])
    distance = np.array([str(row["dependency_distance"]) for row in index for _ in row["positions"]])
    if not len(raw) or len(raw) != len(dataset) or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Expected nonempty, finite nonnegative raw sensitivities")
    return raw, dataset, context, distance


def fit_statistics(index, epsilon=1e-6):
    if not index or any(row["split"] != "train" for row in index):
        raise ValueError("Normalization can only be fitted on training positions")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    raw, dataset, _, _ = labels_and_scores(index)
    values = {"all": raw, **{name: raw[dataset == name] for name in np.unique(dataset)}}
    return {
        "epsilon": epsilon, "percentile_method": "numpy linear",
        "groups": {key: {"positions": len(scores), "raw": percentiles(scores),
                         "degenerate": bool(scores.max() <= epsilon)}
                   for key, scores in values.items()},
    }


def normalize(raw, dataset, statistics, scope, method, percentile):
    raw = np.asarray(raw, dtype=np.float64)
    dataset = np.asarray(dataset)
    if (raw.shape != dataset.shape or not np.isfinite(raw).all() or (raw < 0).any()
            or scope not in {"global", "dataset"} or method not in {"linear", "log1p"}
            or percentile not in PERCENTILES):
        raise ValueError("Invalid normalization input or configuration")
    epsilon = statistics["epsilon"]
    normalized = np.zeros_like(raw)
    clipped = np.zeros(len(raw), dtype=bool)
    groups = {"all": np.ones(len(raw), dtype=bool)} if scope == "global" else {
        label: dataset == label for label in np.unique(dataset)
    }
    transform = np.log1p if method == "log1p" else lambda values: values
    for key, mask in groups.items():
        if key not in statistics["groups"]:
            raise ValueError(f"No training normalization for {key}")
        group = statistics["groups"][key]
        if not group["degenerate"]:
            denominator = max(transform(group["raw"][f"p{percentile}"]), epsilon)
            ratio = transform(raw[mask]) / denominator
            normalized[mask] = np.clip(ratio, 0, 1)
            clipped[mask] = ratio > 1
    return normalized, clipped


def dependency_weights(normalized, alpha):
    normalized = np.asarray(normalized, dtype=np.float64)
    if (not np.isfinite(alpha) or alpha < 0
            or not np.isfinite(normalized).all() or np.any((normalized < 0) | (normalized > 1))):
        raise ValueError("Require finite nonnegative alpha and normalized scores in [0, 1]")
    weight = 1 + alpha * normalized
    if not np.isfinite(weight).all() or np.any((weight < 1) | (weight > 1 + alpha)):
        raise ValueError("Weights exceed finite configured bounds")
    return weight


def permutation_index(dataset, context, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, key in enumerate(zip(dataset, context)):
        groups[key].append(i)
    order = np.arange(len(dataset))
    for key in sorted(groups):
        index = groups[key]
        order[index] = rng.permutation(index)
    return order


def effective_sample_size(weight):
    # Scaling first makes the ratio well-defined even for large finite alpha.
    scaled = np.asarray(weight, dtype=np.float64) / np.max(weight)
    return float(scaled.sum() ** 2 / np.square(scaled).sum())


def diagnostics(weight, categories):
    total = float(weight.sum())
    ess = effective_sample_size(weight)
    return {
        **percentiles(weight), "mean": float(weight.mean()), "std": float(weight.std()),
        "emphasis_fraction": float(np.mean(weight > 1)), "ess": ess, "relative_ess": ess / len(weight),
        "mass": {dimension: {key: float(weight[mask].sum() / total) for key, mask in masks.items()}
                 for dimension, masks in categories.items()},
    }


def fit_run(args):
    identity, fingerprints, examples = load_sources(args.run_dir, args.window)
    statistics = fit_statistics([example.index() for example in examples], args.epsilon)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "normalization.json", {
        "schema_version": 1, "score_configuration": identity, "training_sources": fingerprints,
        "fit_split": "train", "fit_mixture": "one contribution per supervised position in the selected training pilots",
        **statistics,
    })


def weight_run(args):
    fit = json_file(args.normalization)
    identity, fingerprints, examples = load_sources(args.run_dir, args.window)
    if fit["schema_version"] != 1 or fit["fit_split"] != "train" or identity != fit["score_configuration"]:
        raise ValueError("Incompatible training-derived normalization")
    index = [example.index() for example in examples]
    raw, dataset, context, distance = labels_and_scores(index)
    categories = {"dataset": dataset, "context": context, "distance": distance}
    masks = {dimension: {label: values == label for label in np.unique(values)}
             for dimension, values in categories.items()}
    by = {dimension: {label: {"positions": int(mask.sum()), "raw": percentiles(raw[mask])}
                      for label, mask in groups.items()} for dimension, groups in masks.items()}
    permutation = permutation_index(dataset, context, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    archives = {"raw": raw, "dataset": dataset, "context": context, "distance": distance,
                "random_permutation": permutation}
    results = {}
    for scope in ("global", "dataset"):
        for method in ("linear", "log1p"):
            for percentile in PERCENTILES:
                key = f"{scope}_{method}_p{percentile}"
                normalized, clipped = normalize(raw, dataset, fit, scope, method, percentile)
                archives[key] = normalized
                result = {
                    "normalized": percentiles(normalized), "clipping_fraction": float(clipped.mean()),
                    "by": {dimension: {label: {"clipping_fraction": float(clipped[mask].mean()),
                                              "normalized": percentiles(normalized[mask])}
                                       for label, mask in groups.items()} for dimension, groups in masks.items()},
                    "alpha": {},
                }
                for alpha in ALPHAS:
                    weight = dependency_weights(normalized, alpha)
                    archives[f"{key}_alpha{alpha:g}"] = weight
                    result["alpha"][f"{alpha:g}"] = diagnostics(weight, masks)
                results[key] = result
    random_stats = {}
    for alpha in ALPHAS:
        weight = archives[f"{PRIMARY}_alpha{alpha:g}"]
        control = weight[permutation]
        random_stats[f"{alpha:g}"] = {
            **diagnostics(control, masks), "changed_fraction": float(np.mean(weight != control)),
        }
    write_json(args.output_dir / "positions.json", index)
    np.savez(args.output_dir / "weights.npz", **archives)
    write_json(args.output_dir / "weights.json", {
        "schema_version": 1, "normalization_sha256": sha256(args.normalization), "score_configuration": identity,
        "sources": fingerprints, "positions": len(raw), "raw": by, "primary": PRIMARY, "configurations": results,
        "random": {"seed": args.seed, "policy": "permute weights within dataset and context category",
                   "source_configuration": PRIMARY, "alpha": random_stats},
        "artifacts": {name: sha256(args.output_dir / name) for name in ("positions.json", "weights.npz")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "weights"))
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--normalization", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "fit":
        fit_run(args)
    elif args.normalization:
        weight_run(args)
    else:
        parser.error("--normalization is required when creating weights")


if __name__ == "__main__":
    main()
