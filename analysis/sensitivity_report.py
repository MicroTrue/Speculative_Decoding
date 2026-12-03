"""Summarize measured B2-A raw sensitivity and render reproducible plots."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from data.dataset_manifest import sha256


ZERO = 1e-6
SUBSTANTIAL = 0.1


def distribution(entries):
    groups = defaultdict(list)
    for group, score in entries:
        groups[group].append(score)
    values = np.array([score for _, score in entries], dtype=np.float64)
    percentiles = np.percentile(values, (50, 90, 95, 99))
    means = np.array([np.mean(items) for items in groups.values()])
    draws = np.random.default_rng(42).choice(means, size=(2000, len(means)), replace=True).mean(1)
    interval = np.quantile(draws, (0.025, 0.975)).tolist() if len(means) > 1 else None
    return {
        "positions": len(values), "groups": len(groups), "mean": float(values.mean()),
        "std": float(values.std()), "median": float(percentiles[0]), "p90": float(percentiles[1]),
        "p95": float(percentiles[2]), "p99": float(percentiles[3]), "maximum": float(values.max()),
        "approximately_zero_fraction": float(np.mean(np.abs(values) <= ZERO)),
        "substantial_fraction": float(np.mean(values >= SUBSTANTIAL)),
        "group_mean": float(means.mean()), "group_bootstrap_ci95": interval,
    }


def category(value):
    return str(value) if not isinstance(value, list) else f"{value[0]}–{value[1]}"


def read_run(directory):
    meta = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    rows_path = directory / "rows.jsonl"
    if sha256(rows_path) != meta["artifacts"]["rows.jsonl"]["sha256"]:
        raise ValueError(f"Run row hash differs: {directory}")
    with rows_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if ([row["sample_id"] for row in rows] != meta["selected_samples"]
            or sum(len(row["prediction_positions"]) for row in rows) != meta["scored_positions"]):
        raise ValueError(f"Run sample or position accounting differs: {directory}")
    return meta, rows


def summarize(meta, rows):
    conditions = {condition for row in rows for condition in row["local"]}
    by = {}
    for key in sorted(conditions):
        evidence = defaultdict(lambda: defaultdict(list))
        identical = []
        fits = []
        for row in rows:
            record = row["local"][key]
            if record["identical_input"]:
                identical.extend(record["kl"])
            for i, value in enumerate(record["kl"]):
                if record["complete_prefix_fits"][i]:
                    fits.append(value)
                point = row["group_id"], value
                evidence["overall"]["all"].append(point)
                evidence["context"][category(row["context_category"])].append(point)
                evidence["response_position"][str(i + 1)].append(point)
                evidence["teacher_correct"][str(row["teacher_correct"][i])].append(point)
                evidence["whole_answer_correct"][str(row["all_tokens_correct_teacher_forced"])].append(point)
                if row["target_dependency_distance"] is not None:
                    distance = str(row["target_dependency_distance"])
                    evidence["distance"][distance].append(point)
                    cell = f"{row['context_category']}/{distance}"
                    evidence["length_distance_cell"][cell].append(point)
        by[key] = {field: {label: distribution(points) for label, points in values.items()}
                   for field, values in evidence.items()}
        by[key]["identical_inputs"] = {"positions": len(identical), "maximum_kl": max(identical, default=None)}
        by[key]["complete_prefix_fits"] = {"positions": len(fits), "maximum_kl": max(fits, default=None)}
    controls = defaultdict(list)
    for row in rows:
        for control, info in row.get("controls", {}).items():
            controls[control].extend((row["group_id"], score) for score in info["kl"])
        if row.get("controls"):
            controls["paired_difference"].extend((row["group_id"], a - b) for a, b in zip(
                row["controls"]["evidence"]["kl"], row["controls"]["irrelevant"]["kl"],
            ))
    diagnostics = {
        "mean_teacher_entropy": float(np.mean([v for row in rows for v in row["teacher_entropy"]])),
        "teacher_token_accuracy": float(np.mean([v for row in rows for v in row["teacher_correct"]])),
        "whole_response_teacher_forced_accuracy": float(np.mean(
            [row["all_tokens_correct_teacher_forced"] for row in rows],
        )),
    }
    checks = [row["historical_reference_check"] for row in rows if "historical_reference_check" in row]
    return {
        "examples": meta["examples"], "positions": meta["scored_positions"], "groups": meta["independent_groups"],
        "runtime": {key: meta[key] for key in (
            "gpu", "elapsed_seconds", "positions_per_second", "gpu_hours", "peak_allocated_bytes",
            "peak_reserved_bytes", "storage_bytes",
        )}, "teacher": diagnostics, "conditions": by,
        "controls": {name: distribution(values) for name, values in controls.items()},
        "reference_check": {key: max(item[key] for item in checks) for key in checks[0]} if checks else {},
    }


def numeric_order(label):
    return int(label.split("–")[0])


def render_figures(output, results, figure_names, window):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "b2a", "font.size": 10})
    figure_runs = {label: results[label] for label in figure_names}
    primary = f"{window}_preserved"

    def save(fig, name, ylabel="Mean forward KL (nats)"):
        ax = fig.axes[0]
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2, axis="y")
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, (_, rows, _) in figure_runs.items():
        values = np.sort(np.array([x for row in rows for x in row["local"][primary]["kl"]]))
        ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=label)
    ax.set_xscale("symlog", linthresh=1e-5)
    ax.set_xlabel(f"Raw full-to-local KL at {window} prompt tokens (nats)")
    save(fig, "raw-sensitivity", "Cumulative fraction of scored positions")

    for field, filename, xlabel in (
            ("context", "context-length", "Context category (tokens)"),
            ("distance", "dependency-distance", "Target evidence distance (tokens)"),
            ("response_position", "response-position", "Reference-token position (one-based)")):
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, (_, rows, stats) in figure_runs.items():
            values = stats["conditions"][primary].get(field, {})
            if not values:
                continue
            keys = sorted(values, key=numeric_order)
            if field == "context":
                x = [np.mean([row["context_tokens"] for row in rows
                              if category(row["context_category"]) == key]) for key in keys]
            else:
                x = list(map(numeric_order, keys))
            ax.plot(x, [values[key]["group_mean"] for key in keys],
                    marker="o" if field != "response_position" else None, label=label)
        ax.set_xlabel(xlabel)
        save(fig, filename, "Mean forward KL across source groups (nats)")

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, (_, _, stats) in figure_runs.items():
        windows = sorted((int(key.split("_")[0]), v["overall"]["all"]["group_mean"])
                         for key, v in stats["conditions"].items() if key.endswith("_preserved"))
        ax.plot([w for w, _ in windows], [value for _, value in windows], marker="o", label=label)
    ax.set_xlabel("Local prompt window (tokens)")
    save(fig, "window-comparison", "Mean forward KL across source groups (nats)")

    fig, ax = plt.subplots(figsize=(7, 4))
    controls = {name: stats["controls"] for name, (_, _, stats) in results.items() if stats["controls"]}
    labels = list(controls)
    x = np.arange(len(labels))
    for i, control in enumerate(("evidence", "irrelevant")):
        data = [controls[name][control] for name in labels]
        means = [item["group_mean"] for item in data]
        bounds = np.array([item["group_bootstrap_ci95"] or [v, v] for item, v in zip(data, means)])
        errors = np.maximum(0, np.stack((np.asarray(means) - bounds[:, 0], bounds[:, 1] - means)))
        ax.bar(x + (i - 0.5) * 0.34, means, width=0.34, label=control.capitalize(), yerr=errors, capsize=3)
    ax.set_xticks(x, labels)
    save(fig, "replacement-controls", "Mean forward KL across source groups (nats)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="Label=directory")
    parser.add_argument("--figure-run", action="append", required=True, help="Include this run label in main plots")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=512)
    args = parser.parse_args()
    results = {}
    for run in args.run:
        label, path = run.split("=", 1)
        if label in results:
            raise ValueError(f"Duplicate report label: {label}")
        meta, rows = read_run(Path(path))
        results[label] = (meta, rows, summarize(meta, rows))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {"effectively_zero_threshold": ZERO, "substantial_threshold": SUBSTANTIAL,
               "bootstrap": "2000 equally weighted whole source-group draws, seed 42",
               "runs": {key: stats for key, (_, _, stats) in results.items()}}
    (args.output_dir / "statistics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    render_figures(args.output_dir, results, args.figure_run, args.window)


if __name__ == "__main__":
    main()
