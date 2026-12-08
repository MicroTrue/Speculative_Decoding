"""Audit completed B4-B runs and emit the checkpoint index and KL curves."""

import argparse
import csv
from pathlib import Path

from data.dataset_manifest import sha256
from distillation.b4b_experiment import METHODS, audit_metrics, snapshot
from distillation.supervision_sources import json_file, json_lines, write_json


def plot_curves(rows, destination):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.2), sharey=True, layout="constrained")
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        for ax, coordinate in zip(axes, ("update", "cumulative_supervised_tokens")):
            ax.plot([row[coordinate] for row in selected], [row["unweighted_kd"] for row in selected],
                    label=method, linewidth=1.3, alpha=0.88)
    for ax, label, boundaries in zip(axes, ("Optimizer update", "Cumulative supervised positions"),
                                      ((12, 36, 60), (7443, 22329, 37215))):
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=0.24)
        for boundary in boundaries:
            ax.axvline(boundary, color="0.45", linewidth=0.8, linestyle=":", zorder=0)
    axes[0].set_ylabel("Unweighted teacher–draft KL (nats)")
    axes[1].legend(frameon=False, ncol=2, loc="upper right")
    figure.suptitle("Full-pilot training KL by optimizer window")
    figure.savefig(destination, format="svg")
    plt.close(figure)


def summarize(root, output):
    preflight, plan, config = snapshot(root)
    windows = json_file(plan / "windows.json")["interleaved"]["windows"]
    entries, rows, methods = [], [], {}
    same_settings = None
    for method in METHODS:
        folder = root / method
        run = json_file(folder / "run.json")
        summary = json_file(folder / "summary.json")
        index = json_file(folder / "index.json")
        metrics = json_lines(Path(index.get("metrics_file", folder / "metrics.jsonl")))
        audit_metrics(metrics, windows, method, config["training"]["learning_rate"])
        shared = {key: run[key] for key in ("models", "tokenizer", "sample_ids", "cohort_sha256", "order_sha256", "teacher_cache",
                                            "training", "lora", "initialization_id", "initial_adapter_sha256", "source_sha256",
                                            "deterministic_algorithms", "versions", "precision")}
        if same_settings is not None and shared != same_settings:
            raise ValueError(f"Shared experimental prerequisites differ for {method}")
        same_settings = shared
        checkpoints = index["checkpoints"]
        if ([entry["updates"] for entry in checkpoints] != [12, 36, 60] or not summary["frozen_unchanged"]
                or summary["final_adapter_sha256"] != checkpoints[-1]["adapter_tensor_sha256"]
                or summary["nonfinite_events"] or not summary["adapter_changed"]):
            raise ValueError(f"Run did not satisfy final comparison criteria for {method}")
        for entry in checkpoints:
            path = Path(entry["directory"])
            files = json_file(path / "checkpoint.json")["artifacts"]
            required = {"adapter_model.safetensors", "adapter_config.json", "handoff.json", "trainer_state.pt"}
            if (entry["validation_status"] != "passed" or entry["method"] != method
                    or sha256(path / "adapter_model.safetensors") != entry["adapter_sha256"]
                    or not entry["frozen_parameters_verified"] or not required <= files.keys()
                    or files.keys() - required - {"README.md"}
                    or any(sha256(path / name) != expected for name, expected in files.items())):
                raise ValueError(f"Published checkpoint has changed: {path}")
            entries.append(entry)
        total_tokens, total_input, kl_sum = 0, 0, 0.0
        for event in metrics:
            total_tokens += event["supervised_tokens"]
            total_input += event["input_tokens"]
            kl_sum += event["unweighted_numerator"]
            rows.append({"method": method, "update": event["updates"], "cumulative_supervised_tokens": total_tokens,
                         "cumulative_input_tokens": total_input, "cumulative_unweighted_kd": kl_sum / total_tokens,
                         **{key: event[key] for key in ("weighted_kd", "unweighted_kd", "weighted_numerator", "weight_denominator",
                                                         "unweighted_numerator", "supervised_tokens", "input_tokens", "gradient_norm",
                                                         "learning_rate", "adapter_sha256", "wall_seconds", "cache_read_seconds",
                                                         "forward_backward_seconds", "optimizer_seconds", "nonfinite_events",
                                                         "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")}})
        by_pass = []
        for start in range(0, len(metrics), 12):
            block = metrics[start:start + 12]
            seconds = sum(m["wall_seconds"] for m in block)
            by_pass.append({"pass": start // 12 + 1, "window_seconds": seconds,
                            "weighted_kd": sum(m["weighted_numerator"] for m in block) / sum(m["weight_denominator"] for m in block),
                            "unweighted_kd": sum(m["unweighted_numerator"] for m in block) / sum(m["supervised_tokens"] for m in block),
                            "input_tokens_per_second": sum(m["input_tokens"] for m in block) / seconds})
        methods[method] = {"alpha": checkpoints[-1]["alpha"], "summary": summary, "passes": by_pass,
                           "gpu": index["gpu"], "free_storage_after_bytes": index["free_storage_after_bytes"],
                           "max_window_denominator_absolute_difference": max(abs(event["weight_denominator"]
                               - window["weight_denominators_fp32"]["1.0"][method]) for event, window in zip(metrics, windows)),
                           "checkpoints_bytes": sum(entry["checkpoint_bytes"] for entry in checkpoints)}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "checkpoint-index.json", {"run_root": str(root), "models": config["models"],
               "methods": list(METHODS), "M0": config["M0"], "checkpoints": entries,
               "validation_split_manifest": "data/processed/b4a-validation-final/validation.json",
               "member_a_generation_manifest": "data/processed/b4a-validation-final/member-a.json"})
    write_json(output / "summary.json", {"run_root": str(root), "preflight": preflight, "methods": methods,
               "matched_budget": config["scheduled_checkpoints"], "initialization_id": same_settings["initialization_id"],
               "training_cohort_sha256": same_settings["cohort_sha256"], "training_order_sha256": same_settings["order_sha256"],
               "total_optimization_gpu_hours": sum(item["summary"]["wall_seconds"] for item in methods.values()) / 3600,
               "total_run_gpu_hours": sum(item["summary"]["elapsed_seconds"] for item in methods.values()) / 3600,
               "total_checkpoint_bytes": sum(entry["checkpoint_bytes"] for entry in entries)})
    with (output / "training-curves.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_curves(rows, output / "training-kl.svg")
    print(f"Audited {len(methods)} methods, {len(rows)} optimizer windows, and {len(entries)} checkpoints", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root, args.output)


if __name__ == "__main__":
    main()
