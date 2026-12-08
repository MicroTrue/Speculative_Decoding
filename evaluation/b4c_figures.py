"""Plot the B4-C figures and write the exact scalar data beside each figure."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from distillation.supervision_sources import json_file
from evaluation.b4c_statistics import METHODS, WORKLOADS, write_csv


COLORS = dict(zip(("M0", *METHODS), ("#4c4c4c", "#1f77b4", "#d62728", "#9467bd", "#2ca02c", "#ff7f0e", "#17a1a5")))
NAMES = {"retrieval": "Retrieval", "pg19": "PG-19", "ultrachat": "UltraChat"}


def layout(count, height=3.6):
    fig, axes = plt.subplots(1, count, figsize=(max(6, 3.4 * count), height), layout="constrained", squeeze=False)
    return fig, axes[0]


def finish(fig, output, name, data):
    fig.savefig(output / f"{name}.svg", format="svg", metadata={"Date": None})
    write_csv(output / f"{name}.csv", data)
    plt.close(fig)


def metric(result, name, scale=1):
    entry = result["metrics"][name]
    ci = entry["token_ci95"] or [None, None]
    return {"positions": result["positions"], "source_groups": result["groups"],
            "token_weighted": scale * entry["token_weighted"] if entry["token_weighted"] is not None else None,
            "group_balanced": scale * entry["group_balanced"] if entry["group_balanced"] is not None else None,
            "ci_low": scale * ci[0] if ci[0] is not None else None, "ci_high": scale * ci[1] if ci[1] is not None else None}


def configure(axis, title, x=None, y=None):
    axis.set_title(title)
    axis.grid(axis="y", alpha=.22)
    if x:
        axis.set_xlabel(x)
    if y:
        axis.set_ylabel(y)


def indicators(axis, x, rows, color, method, offset=0.0):
    xs, ys = [], []
    for point, row in zip(x, rows):
        value = row["token_weighted"]
        if value is None:
            continue
        xs.append(point + offset)
        ys.append(value)
        if row["ci_low"] is not None:
            axis.vlines(point + offset, row["ci_low"], row["ci_high"], color=color, alpha=.55, linewidth=1.15, zorder=2)
    axis.plot(xs, ys, marker="o", markersize=4, color=color, label=method, linewidth=1.25)


def training_figure(source, output):
    with source.open(encoding="utf-8", newline="") as handle:
        rows = [{key: record[key] for key in ("method", "update", "cumulative_supervised_tokens", "unweighted_kd",
                                              "gradient_norm", "input_tokens", "wall_seconds")} for record in csv.DictReader(handle)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    kl, norms, throughput, cost = axes.flat
    for i, method in enumerate(METHODS):
        selected = [row for row in rows if row["method"] == method]
        color = COLORS[method]
        kl.plot([float(x["cumulative_supervised_tokens"]) / 1000 for x in selected], [float(x["unweighted_kd"]) for x in selected],
                label=method, color=color, linewidth=1.15)
        norms.plot([int(x["update"]) for x in selected], [float(x["gradient_norm"]) for x in selected], color=color, linewidth=1.1)
        seconds = sum(float(x["wall_seconds"]) for x in selected)
        rate = sum(float(x["input_tokens"]) for x in selected) / seconds
        throughput.bar(i, rate, color=color)
        cost.bar(i, seconds / 3600, color=color)
        for row in selected:
            row.update(method_input_tokens_per_second=rate, method_gpu_hours=seconds/3600)
    configure(kl, "Training convergence", "Supervised positions (thousands)", "Unweighted KL (nats)")
    configure(norms, "Gradient norms", "Optimizer update", "Pre-clip norm")
    norms.set_yscale("log")
    configure(throughput, "Training throughput", y="Input tokens / s")
    configure(cost, "Measured optimization cost", y="GPU-hours")
    for axis in (throughput, cost):
        axis.set_xticks(range(6), METHODS, rotation=16)
    kl.legend(frameon=False, ncol=2, fontsize=8)
    finish(fig, output, "01-training-convergence", rows)
    return rows


def trajectories(result, output):
    fig, axes = layout(3)
    data = []
    for dataset, ax in zip(WORKLOADS, axes):
        tag = f"dataset/{dataset}"
        for method in ("M0", *METHODS):
            passes = [0] if method == "M0" else [1, 3, 5]
            rows = [{"dataset": dataset, "method": method, "passes": p,
                     **metric(result["absolute"][method if p == 0 else f"{method}@{p}"][tag], "kl")} for p in passes]
            data.extend(rows)
            if method == "M0":
                ax.axhline(rows[0]["token_weighted"], color=COLORS[method], linestyle="--", label=method)
            else:
                ax.plot(passes, [row["token_weighted"] for row in rows], "o-", color=COLORS[method], markersize=3, label=method)
        configure(ax, NAMES[dataset], "Training passes", "Forward KL (nats)")
        ax.set_xticks([1, 3, 5])
    axes[-1].legend(frameon=False, fontsize=8, ncol=2)
    finish(fig, output, "02-heldout-kl", data)


def agreement(result, output):
    fig, axes = layout(3)
    data = []
    for dataset, ax in zip(WORKLOADS, axes):
        for x, method in enumerate(("M0", *METHODS)):
            row = {"dataset": dataset, "method": method, "passes": 0 if method == "M0" else 5,
                   **metric(result["absolute"][method if method == "M0" else f"{method}@5"][f"dataset/{dataset}"], "top1", 100)}
            data.append(row)
            indicators(ax, [x], [row], COLORS[method], method)
        configure(ax, NAMES[dataset], y="Teacher–draft top-1 agreement (%)")
        ax.set_xticks(range(7), ("M0", *METHODS), rotation=43)
    finish(fig, output, "03-top1-agreement", data)


def sensitivity(result, output):
    fig, axes = layout(4)
    data = []
    for dataset, ax in zip(("all", *WORKLOADS), axes):
        key = "M3@5 vs M2@5"
        rows = [{"dataset": dataset, "quintile": q, "comparison": key,
                 **metric(result["contrasts"][key][f"sensitivity/{dataset}/Q{q}"], "kl")} for q in range(1, 6)]
        data.extend(rows)
        indicators(ax, list(range(1, 6)), rows, COLORS["M3"], "M3 versus M2")
        ax.axhline(0, color="0.4", linewidth=.8)
        ax.set_xticks(range(1, 6), [f"Q{i}" for i in range(1, 6)])
        configure(ax, NAMES.get(dataset, "All positions"), "Frozen sensitivity quintile", "KL improvement (nats)")
    finish(fig, output, "04-sensitivity-increment", data)


def contexts(result, output):
    fig, axes = layout(3)
    data = []
    for dataset, ax in zip(WORKLOADS, axes):
        tags = sorted((key for key in result["absolute"]["M0"] if key.startswith(f"context/{dataset}/")),
                      key=lambda key: int(key.rsplit("/", 1)[-1].split("–")[0]))
        for i, method in enumerate(METHODS):
            rows = [{"dataset": dataset, "method": method, "context": tag.rsplit("/", 1)[-1],
                     **metric(result["contrasts"][f"{method}@5 vs M0"][tag], "kl")} for tag in tags]
            data.extend(rows)
            indicators(ax, list(range(len(tags))), rows, COLORS[method], method, (i - 2.5) * .06)
        ax.set_xticks(range(len(tags)), [tag.rsplit("/", 1)[-1] for tag in tags], rotation=15)
        ax.axhline(0, color="0.4", linewidth=.8)
        configure(ax, NAMES[dataset], "Frozen context category (tokens)", "KL improvement vs M0 (nats)")
    axes[-1].legend(frameon=False, fontsize=8, ncol=2)
    finish(fig, output, "05-context-improvement", data)


def retrieval(result, output):
    fig, axes = layout(2, 4.2)
    data = []
    tags = sorted((tag for tag in result["absolute"]["M0"] if tag.startswith("retrieval/distance-at-8192/")),
                  key=lambda t: int(t.rsplit("/", 1)[-1]))
    for method in ("M0", *METHODS):
        rows = []
        for tag in tags:
            for key in ("kl", "reference_top1"):
                row = {"method": method, "context": 8192, "distance": int(tag.rsplit("/", 1)[-1]), "metric": key,
                       **metric(result["absolute"][method if method == "M0" else f"{method}@5"][tag], key, 1 if key == "kl" else 100)}
                rows.append(row)
        data.extend(rows)
        for ax, key in zip(axes, ("kl", "reference_top1")):
            current = [row for row in rows if row["metric"] == key]
            ax.plot([row["distance"] for row in current], [row["token_weighted"] for row in current], "o-", markersize=3,
                    color=COLORS[method], label=method)
    distances = [int(tag.rsplit("/", 1)[-1]) for tag in tags]
    for ax, title, key in zip(axes, ("Teacher–draft KL at 8K", "Reference accuracy at 8K"),
                              ("Forward KL (nats)", "Reference-token top-1 (%)")):
        configure(ax, title, "Evidence distance (tokens, log scale)", key)
        ax.set_xscale("log", base=2)
        ax.set_xticks(distances, distances)
    axes[-1].legend(frameon=False, ncol=2, fontsize=8)
    finish(fig, output, "06-retrieval-distance", data)


def retention(result, output):
    fig, axes = layout(2, 4.1)
    data = []
    tags = sorted((key for key in result["absolute"]["M0"] if key.startswith("context/ultrachat/")),
                  key=lambda key: int(key.rsplit("/", 1)[-1].split("–")[0]))
    for ax, (metric_name, control, scale) in zip(axes, (("kl", "M0", 1), ("top1", "M2@5", 100))):
        for i, method in enumerate(METHODS):
            comparison = f"{method}@5 vs {control}"
            if method == "M2" and control == "M2@5":
                continue
            rows = [{"method": method, "context": tag.rsplit("/", 1)[-1], "metric": metric_name, "baseline": control,
                     **metric(result["contrasts"][comparison][tag], metric_name, scale)} for tag in tags]
            data.extend(rows)
            indicators(ax, list(range(len(tags))), rows, COLORS[method], method, (i - 2.5) * .06)
        ax.set_xticks(range(len(tags)), [tag.rsplit("/", 1)[-1] for tag in tags])
        ax.axhline(0, color="0.4", linewidth=.8)
        title = "KL improvement vs M0 (nats)" if metric_name == "kl" else "Agreement change vs M2 (pp)"
        configure(ax, "UltraChat retention", "Frozen context category (tokens)", title)
    axes[0].legend(frameon=False, ncol=2, fontsize=8)
    finish(fig, output, "07-short-context-retention", data)


def cost_alignment(result, training, output):
    fig, axes = layout(2, 4.1)
    data = []
    for ax, (tag, title) in zip(axes, (("all", "All validation positions"), ("long/4096-plus", "Contexts from 4K onward"))):
        for method in METHODS:
            windows = [row for row in training if row["method"] == method]
            points = [{"method": method, "passes": p, "stratum": tag, "cumulative_gpu_hours": sum(float(w["wall_seconds"])
                        for w in windows[:12 * p]) / 3600, **metric(result["contrasts"][f"{method}@{p} vs M0"][tag], "kl")} for p in (1, 3, 5)]
            data.extend(points)
            indicators(ax, [row["cumulative_gpu_hours"] for row in points], points, COLORS[method], method)
        configure(ax, title, "Measured cumulative training GPU-hours", "Held-out KL improvement vs M0 (nats)")
    axes[-1].legend(frameon=False, fontsize=8, ncol=2)
    finish(fig, output, "08-cost-versus-alignment", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--training-curves", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json_file(args.results)
    args.output.mkdir(parents=True, exist_ok=False)
    training = training_figure(args.training_curves, args.output)
    for create in (trajectories, agreement, sensitivity, contexts, retrieval, retention):
        create(result, args.output)
    cost_alignment(result, training, args.output)
    print("Wrote eight figures and their scalar CSVs")


if __name__ == "__main__":
    main()
