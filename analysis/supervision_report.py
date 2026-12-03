"""Analyze measured B2-B weights, draft mismatch, and exact cache I/O."""

import argparse
from pathlib import Path

import numpy as np

from data.dataset_manifest import sha256
from distillation.sensitivity_weights import ALPHAS, PERCENTILES, PRIMARY
from distillation.supervision_sources import json_file, json_lines, write_json


def pearson_sums(sums):
    n, sx, sy, sxx, syy, sxy = np.moveaxis(sums, -1, 0)
    covariance = n * sxy - sx * sy
    variance = (n * sxx - sx ** 2) * (n * syy - sy ** 2)
    return np.divide(covariance, np.sqrt(np.maximum(0, variance)),
                     out=np.full_like(covariance, np.nan), where=variance > 0)


def group_correlation(x, y, groups, seed=42, draws=2000):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    distinct, inverse = np.unique(groups, return_inverse=True)
    terms = (np.ones_like(x), x, y, x ** 2, y ** 2, x * y)
    stats = np.column_stack([np.bincount(inverse, weights=term, minlength=len(distinct)) for term in terms])
    estimate = float(pearson_sums(stats.sum(axis=0)))
    result = {"positions": len(x), "groups": len(distinct),
              "r": estimate if np.isfinite(estimate) else None, "ci95": None}
    if len(distinct) > 1 and np.isfinite(estimate):
        indices = np.random.default_rng(seed).integers(len(distinct), size=(draws, len(distinct)))
        boot = pearson_sums(stats[indices].sum(axis=1))
        valid = boot[np.isfinite(boot)]
        if len(valid):
            result["ci95"] = np.quantile(valid, (0.025, 0.975)).tolist()
    return result


def residuals(values, position, entropy, dataset):
    design = np.column_stack([np.ones(len(values)), np.log1p(position), entropy, *(
        dataset == name for name in np.unique(dataset)[1:]
    )])
    fitted = design @ np.linalg.lstsq(design, values, rcond=None)[0]
    return values - fitted


def read_mismatch(directory):
    path = directory / "rows.jsonl"
    meta = json_file(directory / "manifest.json")
    if sha256(path) != meta["rows_sha256"]:
        raise ValueError("Draft mismatch rows differ from their manifest")
    rows = json_lines(path)
    result = {key: [] for key in ("dataset", "group", "context", "distance", "position", "entropy",
                                   "sensitivity", "kl", "tv", "disagreement")}
    for row in rows:
        count = len(row["positions"])
        for key, value in (
            ("dataset", row["dataset"]), ("group", f"{row['dataset']}:{row['group_id']}"),
            ("context", f"{row['dataset']} {row['context_category']}"), ("distance", str(row["dependency_distance"])),
        ):
            result[key].extend([value] * count)
        result["position"].extend(range(count))
        for key, values in (
            ("entropy", row["teacher_entropy"]), ("sensitivity", row["sensitivity"]),
            ("kl", row["draft_kl"]), ("tv", row["draft_tv"]),
            ("disagreement", [not same for same in row["draft_top1_agreement"]]),
        ):
            if len(values) != count:
                raise ValueError("Mismatch vectors differ from supervised positions")
            result[key].extend(values)
    if len(rows) != meta["examples"] or len(result["kl"]) != meta["positions"]:
        raise ValueError("Draft mismatch counts differ from the completion manifest")
    return {key: np.asarray(value) for key, value in result.items()}, meta, rows


def correlations(data):
    output = {}
    dataset = data["dataset"]
    for dimension in ("overall", "dataset", "context", "distance"):
        labels = data[dimension] if dimension != "overall" else np.full(len(dataset), "all")
        sections = output[dimension] = {}
        for category in np.unique(labels):
            if dimension == "distance" and category == "None":
                continue
            mask = labels == category
            x = data["sensitivity"][mask]
            groups = data["group"][mask]
            design = (data["position"][mask], data["entropy"][mask], dataset[mask])
            result = sections[category] = {}
            for metric in ("kl", "tv", "disagreement"):
                y = data[metric][mask].astype(np.float64)
                result[metric] = group_correlation(x, y, groups)
                if dimension in {"overall", "dataset"}:
                    result[f"{metric}_adjusted"] = group_correlation(
                        residuals(x, *design), residuals(y, *design), groups,
                    )
    return output


def cache_metrics(directory, verification):
    meta = json_file(directory / "manifest.json")
    verify = json_file(verification / f"b2b-{directory.name}-verify.txt")
    shards = meta["shards"]
    positions = sum(row["scored_positions"] for row in shards)
    reused = sum(row["reused_positions"] for row in shards)
    byte_count = meta["storage_bytes"]
    teacher = sum(row["teacher_seconds"] for row in shards)
    serialization = sum(row["serialization_seconds"] for row in shards)
    warm = sum(row["warm_reload_verify_seconds"] for row in shards)
    read = verify["read_and_integrity_seconds"]
    if positions + reused != meta["positions"] or verify["positions"] != meta["positions"]:
        raise ValueError(f"Cache accounting differs: {directory}")
    return {
        "examples": len(shards), "positions": meta["positions"], "new_positions": positions,
        "reused_positions": reused, "storage_bytes": byte_count,
        "teacher_seconds": teacher, "teacher_gpu_hours": sum(
            row["teacher_seconds"] for row in shards if row["teacher_device"] == "cuda") / 3600,
        "peak_allocated_bytes": max((row["peak_allocated_bytes"] or 0 for row in shards), default=0),
        "build_seconds": meta["final_build_session_seconds"],
        "serialization_seconds": serialization, "warm_reload_seconds": warm,
        "integrity_read_seconds": read, "serialization_MiB_per_second": byte_count / 2 ** 20 / serialization,
        "warm_reload_MiB_per_second": byte_count / 2 ** 20 / warm,
        "integrity_read_MiB_per_second": verify["payload_bytes"] / 2 ** 20 / read,
    }


def render(output, arrays, summary, mismatch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "b2b", "font.size": 10})
    datasets = np.unique(arrays["dataset"])
    configs = summary["configurations"]

    def save(fig, filename):
        for ax in fig.axes:
            ax.grid(axis="y", alpha=0.2)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(output / f"{filename}.svg", metadata={"Date": None})
        plt.close(fig)

    def ecdf(ax, values, label):
        sorted_values = np.sort(values)
        ax.step(sorted_values, np.arange(1, len(values) + 1) / len(values), where="post", label=label)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for name in datasets:
        mask = arrays["dataset"] == name
        ecdf(axes[0], arrays["raw"][mask], name)
        ecdf(axes[1], arrays[PRIMARY][mask], name)
    axes[0].set_xscale("symlog", linthresh=1e-5)
    axes[0].set(xlabel="Raw sensitivity (nats)", ylabel="Cumulative fraction")
    axes[1].set(xlabel="Global linear P95 sensitivity")
    save(fig, "raw-normalized")

    fig, axes = plt.subplots(1, len(datasets), figsize=(10, 4), sharey=True)
    for ax, name in zip(axes, datasets):
        for scope in ("global", "dataset"):
            y = [configs[f"{scope}_linear_p{p}"]["by"]["dataset"][name]["clipping_fraction"] * 100
                 for p in PERCENTILES]
            ax.plot(PERCENTILES, y, marker="o", label=scope)
        ax.set(title=name, xlabel="Percentile", xticks=PERCENTILES)
    axes[0].set_ylabel("Positions above clipping threshold (%)")
    save(fig, "clipping-percentiles")

    fig, ax = plt.subplots(figsize=(7, 4))
    for alpha in ALPHAS:
        ecdf(ax, arrays[f"{PRIMARY}_alpha{alpha:g}"], f"α = {alpha:g}")
    ax.set(xlabel="Training weight", ylabel="Cumulative fraction")
    save(fig, "weight-distributions")

    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(ALPHAS))
    for name in datasets:
        mass = np.array([configs[PRIMARY]["alpha"][f"{alpha:g}"]["mass"]["dataset"][name]
                         for alpha in ALPHAS]) * 100
        ax.bar(np.arange(len(ALPHAS)), mass, bottom=bottom, label=name)
        bottom += mass
    ax.set(xlabel="α", ylabel="Weight mass (%)", xticks=range(len(ALPHAS)), xticklabels=ALPHAS)
    save(fig, "dataset-weight-mass")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, ylabel in zip(axes, ("kl", "tv"), ("Teacher-to-draft KL (nats)", "Total variation")):
        for name in datasets:
            mask = mismatch["dataset"] == name
            ax.scatter(mismatch["sensitivity"][mask], mismatch[metric][mask],
                       s=5, alpha=0.35, rasterized=True, label=name)
        ax.set_xscale("symlog", linthresh=1e-5)
        if metric == "kl":
            ax.set_yscale("symlog", linthresh=1e-4)
        ax.set(xlabel="Raw sensitivity (nats)", ylabel=ylabel)
    save(fig, "sensitivity-draft-mismatch")

    fig, ax = plt.subplots(figsize=(8, 4))
    boundaries = [-1, 1e-6, 0.01, 0.1, 1, np.inf]
    for name in datasets:
        positions = mismatch["dataset"] == name
        rates = []
        for lo, hi in zip(boundaries, boundaries[1:]):
            mask = positions & (mismatch["sensitivity"] > lo) & (mismatch["sensitivity"] <= hi)
            rates.append(float(mismatch["disagreement"][mask].mean()) * 100 if mask.any() else np.nan)
        ax.plot(range(len(rates)), rates, marker="o", label=name)
    ax.set(xlabel="Raw sensitivity bin (nats)", ylabel="Top-1 disagreement (%)", xticks=range(5),
           xticklabels=["≤1e-6", "1e-6–.01", ".01–.1", ".1–1", ">1"])
    save(fig, "sensitivity-top1-disagreement")

    fig, ax = plt.subplots(figsize=(7, 4))
    for key in (PRIMARY, "global_log1p_p95", "dataset_linear_p95"):
        y = [configs[key]["alpha"][f"{a:g}"]["relative_ess"] * 100 for a in ALPHAS]
        ax.plot(ALPHAS, y, marker="o", label=key)
    ax.set(xlabel="α", ylabel="Effective sample size (% of positions)", xticks=ALPHAS)
    save(fig, "effective-sample-size")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cache = summary["caches"]
    names = [key.removeprefix("cache-") for key in cache]
    axes[0].bar(names, [value["storage_bytes"] / 2 ** 30 for value in cache.values()])
    axes[0].set_ylabel("Teacher log-probabilities (GiB)")
    x = np.arange(len(names))
    for i, (name, key) in enumerate((
        ("Write + fsync", "serialization_MiB_per_second"),
        ("Warm read + compare", "warm_reload_MiB_per_second"),
        ("Read + integrity scan", "integrity_read_MiB_per_second"),
    )):
        axes[1].bar(x + (i - 1) * 0.24, [value[key] for value in cache.values()], 0.24, label=name)
    axes[1].set(xticks=x, xticklabels=names, ylabel="Measured throughput (MiB/s)")
    save(fig, "cache-storage-io")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--mismatch-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, action="append", required=True)
    parser.add_argument("--verification-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = json_file(args.weights_dir / "weights.json")
    for name, fingerprint in summary["artifacts"].items():
        if sha256(args.weights_dir / name) != fingerprint:
            raise ValueError(f"Weight artifact differs from its manifest: {name}")
    mismatch, meta, rows = read_mismatch(args.mismatch_dir)
    index = json_file(args.weights_dir / "positions.json")
    if (meta["score_configuration"] != summary["score_configuration"]
            or meta["dataset_sources"] != summary["sources"]
            or [{key: value for key, value in row.items() if key in expected}
                for row, expected in zip(rows, index)] != index
            or len(rows) != len(index)):
        raise ValueError("Weight and draft diagnostics differ in configuration or sample-position alignment")
    summary["mismatch_correlation"] = correlations(mismatch)
    summary["mismatch_run"] = meta
    summary["caches"] = {path.name: cache_metrics(path, args.verification_dir) for path in args.cache_dir}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with np.load(args.weights_dir / "weights.npz", allow_pickle=False) as arrays:
        if not np.array_equal(arrays["raw"], mismatch["sensitivity"]):
            raise ValueError("Weight and mismatch raw sensitivity vectors differ")
        render(args.output_dir, arrays, summary, mismatch)
    write_json(args.output_dir / "statistics.json", summary)


if __name__ == "__main__":
    main()
