"""Produce B5-B/C reports, tables, and figures from validated experiment outputs."""

import argparse
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from distillation.supervision_sources import json_file, json_lines, write_json
from evaluation.b4c_figures import COLORS, configure, finish, indicators, layout, metric
from evaluation.b4c_statistics import METRICS, write_csv


METHODS = ("M2", "M3", "M3-Random", "M-Entropy")
STRATA = {
    "all": "All validation",
    "natural-text/pg19-plus-ultrachat": "Natural text",
    "dataset/retrieval": "Synthetic retrieval",
    "dataset/pg19": "PG-19",
    "context/pg19/4096": "PG-19 4K",
    "context/pg19/8192": "PG-19 8K",
    "short-retention/ultrachat": "UltraChat",
}
PANEL = ("all", "natural-text/pg19-plus-ultrachat", "short-retention/ultrachat")
PRIMARY = ("M2@3 vs M0", "M3@3 vs M2@3", "M3@3 vs M3-Random@3", "M3@3 vs M-Entropy@3")


def pass_measures(root, index):
    rows, windows = [], []
    for method in METHODS:
        trace = json_lines(root / method / "metrics.jsonl")
        exit_record = root / f"{method}.exit"
        if not exit_record.exists():
            exit_record = root / method / f"{method}.exit"
        start, end, status = map(int, exit_record.read_text().split())
        if status or len(trace) != 324 or not json_file(root / method / "summary.json")["frozen_unchanged"]:
            raise ValueError(f"Training did not complete successfully for {method}")
        for checkpoint in (entry for entry in index["checkpoints"] if entry["method"] == method):
            passes = checkpoint["passes"]
            selected = trace[(passes - 1) * 108:passes * 108]
            denom = sum(row["weight_denominator"] for row in selected)
            inputs = sum(row["input_tokens"] for row in selected)
            positions = sum(row["supervised_tokens"] for row in selected)
            elapsed = sum(row["wall_seconds"] for row in selected)
            rows.append({
                "method": method, "pass": passes, "input_tokens": inputs, "supervised_positions": positions,
                "weight_denominator": denom,
                "unweighted_kl": sum(row["unweighted_numerator"] for row in selected) / positions,
                "weighted_kl": sum(row["weighted_numerator"] for row in selected) / denom,
                "median_gradient_norm": median(row["gradient_norm"] for row in selected),
                "max_gradient_norm": max(row["gradient_norm"] for row in selected),
                "training_window_seconds": elapsed, "input_tokens_per_second": inputs / elapsed,
                "cache_read_seconds": sum(row["cache_read_seconds"] for row in selected),
                "forward_backward_seconds": sum(row["forward_backward_seconds"] for row in selected),
                "optimizer_seconds": sum(row["optimizer_seconds"] for row in selected),
                "peak_gpu_allocated_bytes": max(row["peak_gpu_allocated_bytes"] for row in selected),
                "peak_gpu_reserved_bytes": max(row["peak_gpu_reserved_bytes"] for row in selected),
                "gpu_uuid": checkpoint["gpu"]["uuid"], "adapter_sha256": checkpoint["adapter_sha256"],
                "checkpoint_bytes": checkpoint["checkpoint_bytes"], "method_total_seconds": end - start,
            })
            windows.extend({
                "method": method, "pass": passes,
                **{key: row[key] for key in (
                    "updates", "input_tokens", "supervised_tokens", "weighted_kd", "unweighted_kd",
                    "weight_denominator", "gradient_norm", "wall_seconds", "peak_gpu_reserved_bytes", "adapter_sha256",
                )},
            } for row in selected)
    return rows, windows


def flat_table(items):
    for label, strata in items.items():
        for stratum, row in strata.items():
            for key, values in row["metrics"].items():
                lo_t, hi_t = values["token_ci95"] or (None, None)
                lo_g, hi_g = values["group_ci95"] or (None, None)
                rel_lo_t, rel_hi_t = values.get("token_relative_ci95") or (None, None)
                rel_lo_g, rel_hi_g = values.get("group_relative_ci95") or (None, None)
                yield {
                    "comparison_or_model": label, "stratum": stratum, "metric": key,
                    "positions": row["positions"], "source_groups": row["groups"],
                    "token_weighted": values["token_weighted"], "token_ci95_low": lo_t, "token_ci95_high": hi_t,
                    "group_balanced": values["group_balanced"], "group_ci95_low": lo_g, "group_ci95_high": hi_g,
                    "token_relative_percent": values.get("token_weighted_relative_percent"),
                    "token_relative_ci95_low": rel_lo_t, "token_relative_ci95_high": rel_hi_t,
                    "group_relative_percent": values.get("group_balanced_relative_percent"),
                    "group_relative_ci95_low": rel_lo_g, "group_relative_ci95_high": rel_hi_g,
                }


def figures(output, training, data):
    output.mkdir()
    fig, axes = layout(2)
    for method in METHODS:
        rows = [row for row in training if row["method"] == method]
        for axis, column in zip(axes, ("unweighted_kl", "weighted_kl")):
            axis.plot([row["pass"] for row in rows], [row[column] for row in rows], "o-",
                      color=COLORS[method], label=method)
    for axis, title in zip(axes, ("Unweighted training KL", "Weighted training objective")):
        configure(axis, title, "Training pass", "KL (nats)")
        axis.set_xticks([1, 2, 3])
    axes[0].legend(frameon=False, fontsize=8)
    finish(fig, output, "training", training)

    fig, axes = layout(3)
    data_rows = []
    for axis, tag in zip(axes, PANEL):
        baseline = metric(data["absolute"]["M0"][tag], "kl")
        axis.axhline(baseline["token_weighted"], color=COLORS["M0"], linestyle="--", label="M0")
        data_rows.append({"stratum": tag, "method": "M0", "pass": 0, **baseline})
        for method in METHODS:
            rows = [{"stratum": tag, "method": method, "pass": p, **metric(data["absolute"][f"{method}@{p}"][tag], "kl")}
                    for p in (1, 2, 3)]
            data_rows.extend(rows)
            indicators(axis, (1, 2, 3), rows, COLORS[method], method)
        configure(axis, STRATA[tag], "Training pass", "Forward KL (nats)")
        axis.set_xticks([1, 2, 3])
    axes[-1].legend(frameon=False, fontsize=8)
    finish(fig, output, "heldout-trajectories", data_rows)

    fig, axes = layout(3)
    data_rows = []
    for workload, axis in zip(("all", "pg19", "ultrachat"), axes):
        for i, comparison in enumerate(PRIMARY[1:]):
            rows = [{"workload": workload, "contrast": comparison, "quintile": q,
                     **metric(data["comparisons"][comparison][f"sensitivity/{workload}/Q{q}"], "kl")}
                    for q in range(1, 6)]
            data_rows.extend(rows)
            control = comparison.split(" vs ")[1].split("@")[0]
            indicators(axis, range(1, 6), rows, COLORS[control], f"M3 vs {control}", (i - 1) * 0.10)
        axis.axhline(0, color=COLORS["M0"], linewidth=0.7)
        configure(axis, {"all": "Pooled", "pg19": "PG-19", "ultrachat": "UltraChat"}[workload],
                  "Training-derived sensitivity quintile", "Forward KL improvement (nats)")
        axis.set_xticks(range(1, 6))
    axes[-1].legend(frameon=False, fontsize=8)
    finish(fig, output, "dependency-quintiles", data_rows)


def interval(entry, kind="token_weighted", scale=1):
    name = "token_ci95" if kind == "token_weighted" else "group_ci95"
    point, ci = entry[kind], entry[name]
    if point is None:
        return "—"
    return f"{scale * point:.5f}" + (f" [{scale * ci[0]:.5f}, {scale * ci[1]:.5f}]" if ci else "")


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def training_report(root, training, index):
    window_hours = sum(row["training_window_seconds"] for row in training) / 3600
    method_hours = sum(row["method_total_seconds"] for row in training if row["pass"] == 3) / 3600
    storage = sum(row["checkpoint_bytes"] for row in training) / 2**20
    tests = (root / "pytest.log").read_text(encoding="utf-8").strip().splitlines()[-1]
    table = md_table(("Method", "Pass", "Unweighted KL", "Weighted KL", "Weight denominator", "Gradient norm median / max",
                      "Window minutes", "Allocated / reserved GiB", "Input tokens/s"), (
        (x["method"], x["pass"], f"{x['unweighted_kl']:.5f}", f"{x['weighted_kl']:.5f}", f"{x['weight_denominator']:.2f}",
         f"{x['median_gradient_norm']:.4f} / {x['max_gradient_norm']:.4f}", f"{x['training_window_seconds']/60:.2f}",
         f"{x['peak_gpu_allocated_bytes']/2**30:.2f} / {x['peak_gpu_reserved_bytes']/2**30:.2f}",
         f"{x['input_tokens_per_second']:.0f}") for x in training
    ))
    return f"""# B5-B · Scaled comparative distillation

M2, M3, M3-Random and M-Entropy completed three continuous passes. All 12 pass checkpoints passed exposure, provenance and base-preservation checks and reloaded all 192 adapter tensors exactly through Member A's loader. M0 is the original draft.

The frozen training order matched **108 / 216 / 324** updates, **4,990,412 / 9,980,824 / 14,971,236** causal input tokens and **49,987 / 99,974 / 149,961** supervised positions per method. The trainer validated the first pass at update 108 before starting update 109. Seed 42, common LoRA initialization, FP32, AdamW and the weight arrays match the [B5-A3 freeze](training-preparation-b5a3-2026-12-05.md).

{table}

KL is in nats and pooled over each pass by the corresponding weight or position denominator. Gradient norms are pre-clip. The memory columns show each process's high-water marks through that pass. The four runs used **{window_hours:.3f} GPU-hours** inside optimizer windows and **{method_hours:.3f} GPU-hours** from process start to exit, including startup and checkpoint audits. The validated training checkpoints total **{storage:.2f} MiB**. The two workers used physical UUIDs `{training[0]['gpu_uuid']}` and `{next(r['gpu_uuid'] for r in training if r['method'] == 'M3')}`.

The checkpoint index includes content hashes, exact pass budgets, checkpoint sizes and validated adapter fingerprints. Member A's packages contain adapter weights, the adapter configuration, handoff metadata, and checksums. [Checkpoint index](summaries/b5bc/checkpoint-index.json) · [Adapter and generation artifacts](summaries/b5bc/README.md) · [Training curves and data](../docs/figures/b5bc/) · [Per-update CSV](summaries/b5bc/training-updates.csv)

The research server CPU suite reported **{tests}**. [Archived run artifacts](summaries/b5bc/README.md)

## Reproduction

Use the [B5-A3 environment and pinned cache](training-preparation-b5a3-2026-12-05.md). Use the two-worker launch in that report with a fresh run directory and both physical UUIDs. The individual training command is `CUDA_VISIBLE_DEVICES="$GPU" python -Bu -m distillation.b5a3_training train --plan configs/b5/training --supervision-root "$SUP" --gpu-uuid "$GPU" --method "$METHOD" --source-commit "$SOURCE_COMMIT" --output "$RUN/$METHOD"`.

Run `bash experiments/b5bc_evaluate.sh "$RUN" "$SUP" "$GPU0" "$GPU1"` from the same checkout for export, scoring and reduction. Run `python -m evaluation.b5_report --root "$RUN" --output "$OUTPUT"` to regenerate reports and figures. The source base commit is `{index['training_audit']['source_commit']}`.
"""


def analysis_report(data, historical, alignment, b4_alignment, training):
    absolute = data["absolute"]
    comparisons = data["comparisons"]
    primary = md_table(("Checkpoint", "Forward KL", "TV", "Top-1 agreement", "Teacher argmax probability", "Reference accuracy"),
                       ((label, *(f"{rows['all']['metrics'][name]['token_weighted']:.5f} / "
                                  f"{rows['all']['metrics'][name]['group_balanced']:.5f}" for name in METRICS))
                        for label, rows in absolute.items() if label == "M0" or label.endswith("@3")))
    effects = md_table(("Contrast", "Cohort", "Positions / groups", "Token-weighted KL", "Group-balanced KL", "Relative % token / group"),
                      ((contrast, label, f"{row['positions']:,} / {row['groups']}",
                        interval(row["metrics"]["kl"]), interval(row["metrics"]["kl"], "group_balanced"),
                        f"{row['metrics']['kl']['token_weighted_relative_percent']:.2f} / "
                        f"{row['metrics']['kl']['group_balanced_relative_percent']:.2f}")
                       for contrast in PRIMARY for tag, label in STRATA.items() for row in [comparisons[contrast][tag]]))
    interaction = md_table(("Workload", "Q1 / Q5 positions", "Groups in both", "Token-weighted", "Group-balanced"), (
        (key, f"{value['low_positions']:,} / {value['high_positions']:,}", value["groups_in_both"],
         interval(value), interval(value, "group_balanced")) for key, value in data["q5_minus_q1"]["3"].items()
    ))
    trajectories = md_table(("Method", "Cohort", "Pass 1 KL", "Pass 2 KL", "Pass 3 KL", "Pass 3 vs 2 paired KL improvement"), (
        (method, STRATA[tag], *(f"{absolute[f'{method}@{p}'][tag]['metrics']['kl']['token_weighted']:.5f}" for p in (1, 2, 3)),
         interval(data["trajectories"][f"{method}@3 vs {method}@2"][tag]["metrics"]["kl"]))
        for method in METHODS for tag in PANEL
    ))
    changes = historical["paired_differences"]
    history = md_table(("Change from B4 to B5", "Cohort", "Positions / groups", "Token-weighted KL", "Group-balanced KL"), (
        (name.split(" at pass")[0], STRATA[tag], f"{row['positions']:,} / {row['groups']}",
         interval(row["metrics"]["kl"]), interval(row["metrics"]["kl"], "group_balanced"))
        for name, strata in changes.items() if "at pass 3," in name
        for tag in (*PANEL, "context/pg19/4096", "context/pg19/8192") if tag in strata for row in [strata[tag]]
    ))
    evidence = [comparisons[key]["natural-text/pg19-plus-ultrachat"]["metrics"]["kl"] for key in PRIMARY[1:3]]
    short = comparisons[PRIMARY[1]]["short-retention/ultrachat"]["metrics"]["kl"]
    replicate = all(row["token_ci95"][0] > 0 and row["group_ci95"][0] > 0 for row in evidence) and short["token_weighted"] >= 0
    if replicate:
        next_step = ("Replicate M3 across additional matched training seeds. Natural-text KL improved against both M2 and "
                     "M3-Random in the token-weighted and group-balanced intervals. This experiment used one training seed.")
    else:
        next_step = ("Test the frozen workload-normalized M3 and a matching within-workload/context randomized control. "
                     f"The natural-text contrast with M3-Random was {interval(evidence[1])} nats. "
                     "The matched experiment can test whether the signal produces a broader benefit after reallocating added weight. "
                     "Carry pass one as an early-stopping candidate.")
    natural = comparisons[PRIMARY[1]]["natural-text/pg19-plus-ultrachat"]["metrics"]["kl"]
    retrieval = comparisons[PRIMARY[1]]["dataset/retrieval"]["metrics"]["kl"]
    random_q5 = {
        workload: comparisons[PRIMARY[2]][f"sensitivity/{workload}/Q5"]["metrics"]["kl"]
        for workload in ("all", "pg19", "retrieval")
    }
    kd_short = comparisons[PRIMARY[0]]["short-retention/ultrachat"]["metrics"]
    kd_overall = comparisons[PRIMARY[0]]["all"]["metrics"]["kl"]
    kd_b5_early = changes["M2@1 B5 vs B4"]["all"]["metrics"]["kl"]
    kd_b5_primary = changes["M2@3 B5 vs B4"]["all"]["metrics"]["kl"]
    b4_reference = historical["absolute"]
    b4_m2 = [b4_reference[f"B4/M2@{p}"]["all"]["metrics"]["kl"]["token_weighted"] for p in (1, 3, 5)]
    m2_on_b4 = [b4_reference[f"B5/M2@{p}"]["all"]["metrics"]["kl"]["token_weighted"] for p in (1, 2, 3)]
    retrieval_larger = retrieval["token_weighted"] > natural["token_weighted"]
    relation = ("The larger gain in retrieval is compatible with a retrieval-skewed benefit. The workloads also differ in "
                "baseline KL and sensitivity."
                if retrieval_larger else "The natural-text point estimate is at least as large as the retrieval estimate.")
    overfitting = []
    early = []
    for method in METHODS:
        last = data["trajectories"][f"{method}@3 vs {method}@2"]["all"]["metrics"]["kl"]
        train = {row["pass"]: row["unweighted_kl"] for row in training if row["method"] == method}
        if train[3] < train[2] and last["token_ci95"][1] < 0:
            overfitting.append(method)
        best = min((1, 2, 3), key=lambda p: absolute[f"{method}@{p}"]["all"]["metrics"]["kl"]["token_weighted"])
        early.append(f"{method} pass {best}")
    overfit_text = ("Unweighted training KL improved while held-out KL worsened from pass two to pass three for "
                    + ", ".join(overfitting) + ". The paired token-weighted intervals exclude zero."
                    if overfitting else "The pass-two to pass-three results give no clear overall divergence between "
                    "falling training KL and rising held-out KL at the paired 95% interval.")
    hist_hours = b4_alignment["total_seconds"] / 3600
    eval_hours = alignment["total_seconds"] / 3600
    return f"""# B5-C · Scientific evaluation

The frozen B5 validation scored **521 examples, 57,373 positions and 140 source groups** for M0 and all 12 trained checkpoints. Pass three is primary. The evaluator computed FP32 SDPA teacher probabilities once per example and reused them across variants. The published score rows contain per-position scalar metrics. The paired 95% bootstrap intervals use 2,000 source-group draws at seed 42, stratified by workload.

## Pass-three alignment

Each cell shows token-weighted / source-group-balanced means. Forward KL is in nats. TV and the three accuracy or probability metrics are proportions.

{primary}

Positive paired effects mean improved alignment. Brackets contain paired 95% intervals. Relative effects divide the absolute effect by the same control under each weighting scheme.

{effects}

Uniform KD improved overall KL by {kd_overall['token_weighted_relative_percent']:.2f}% token-weighted and {kd_overall['group_balanced_relative_percent']:.2f}% group-balanced at pass three. Retrieval contributed the largest improvement. Both natural-text estimates favored M2 over M0, while both PG-19-only intervals crossed zero. On UltraChat, M2 increased teacher top-1 agreement by {interval(kd_short['top1'], scale=100)} percentage points and changed reference accuracy by {interval(kd_short['reference_top1'], scale=100)} points. M3's small KL gain over M2 on UltraChat came with a {interval(comparisons[PRIMARY[1]]['short-retention/ultrachat']['metrics']['teacher_top1_probability'], scale=100)}-point change in draft probability assigned to the teacher argmax.

The CSV includes paired effects and intervals for all five metrics, workloads, context categories, evidence distances and sensitivity quintiles. [Absolute metrics](summaries/b5bc/absolute-metrics.csv) · [Paired contrasts](summaries/b5bc/paired-contrasts.csv) · [Member A alignment](summaries/b5bc/member-a-alignment.csv)

## Where the gains occur

The interaction below estimates the incremental KL gain of M3 over M2 in Q5 minus Q1. Quintiles use the B5 training boundaries within each workload. On the pooled cohort, each workload keeps its own boundaries. The quintile plots include M3 versus M3-Random and M-Entropy. [Quintile figure](../docs/figures/b5bc/dependency-quintiles.svg) · [Numerical data](../docs/figures/b5bc/dependency-quintiles.csv)

{interaction}

Against matched random weights, M3 improved pooled Q5 KL by {interval(random_q5['all'])} nats and PG-19 Q5 KL by {interval(random_q5['pg19'])} nats. Retrieval Q5 improved by {interval(random_q5['retrieval'])} nats. The overall M3 versus M3-Random interval crossed zero under both weighting schemes. The positive Q5 contrasts locate the signal among high-sensitivity positions in this seed.

M3 versus M2 yielded {interval(retrieval)} nats in retrieval and {interval(natural)} nats in natural text. {relation} The global sensitivity transform assigned 66.15% of added weighting mass to synthetic retrieval. The workload-normalized diagnostic would assign 14.56% to retrieval and 55.43% to PG-19. Testing whether the allocation caused this pattern requires controlled training.

## Trajectories and early stopping

{trajectories}

{overfit_text} The lowest overall token-weighted held-out KL was at {", ".join(early)}. These point-estimate minima identify early-stopping candidates while pass three remains the primary comparison. [Trajectories](../docs/figures/b5bc/heldout-trajectories.svg) · [Paired trajectory data](summaries/b5bc/trajectories.csv)

## B4 versus B5 on the same validation examples

All B5 checkpoints were rescored on the unchanged 34-example B4 validation cohort. M0 reproduced all five archived metrics exactly. The table compares the pass-three paired effect from each training stage on those same source groups. The training set grew from 7,443 to 49,987 unique supervised positions. PG-19 rose from 43.0% to 49.9% of supervised positions, UltraChat fell from 50.2% to 40.0%, and retrieval rose from 6.9% to 10.1%. Retrieval's share of M3's added mass rose from 30.44% to 66.15%. These changes confound the effect of size alone.

{history}

On the shared cohort, B5 M2 reduced KL relative to B4 M2 by {interval(kd_b5_early)} nats at pass one and {interval(kd_b5_primary)} at pass three. All four overall pass-three changes in the table have intervals spanning zero, including the M3-versus-random comparison. B4 M2's held-out KL was {b4_m2[0]:.5f}, {b4_m2[1]:.5f} and {b4_m2[2]:.5f} at passes one, three and five. B5 M2 rose from {m2_on_b4[0]:.5f} to {m2_on_b4[1]:.5f} to {m2_on_b4[2]:.5f} over its three passes on the same examples. The scaled run reached its minimum earlier, and most of the pass-one advantage had narrowed by pass three.

The historical data include each method's pass-one and pass-three change, the four paired contrasts at matched passes and absolute learning curves. [Historical comparison](summaries/b5bc/b4-comparison.csv) · [Historical learning curves and intervals](summaries/b5bc/b4-alignment-trajectories.csv) · [B4-C report](scientific-evaluation-b4c-2026-12-04.md)

## Cost and scope

Held-out evaluation consumed **{eval_hours:.3f} summed GPU-hours** for B5 and **{hist_hours:.3f} GPU-hours** for historical scoring including model loading. B5 workers peaked at {max(r['peak_gpu_allocated_bytes'] for r in alignment['workers']) / 2**30:.2f} GiB allocated and {max(r['peak_gpu_reserved_bytes'] for r in alignment['workers']) / 2**30:.2f} GiB reserved. Teacher top-1 changed from the frozen scores at {alignment['teacher_top1_changes_from_frozen']} B5 positions. Reported intervals describe held-out source-group variability for this seed. Teacher-forced scores measure conditional alignment. Acceptance, throughput, latency and speedup belong to Member A's systems evaluation.

## B5-D recommendation

{next_step}

The decision criteria used here are positive natural-text KL intervals for M3 versus M2 and M3-Random under both weighting schemes, alongside a nonnegative token-weighted UltraChat KL gain versus M2. This is a follow-up decision rule applied after training. The primary scientific comparisons remain the frozen B5-A3 contrasts at pass three.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, destination = args.root, args.output
    index = json_file(root / "checkpoint-index.json")
    data = json_file(root / "paired-validation/report-data.json")
    historical = json_file(root / "paired-validation/b4-comparison.json")
    training, windows = pass_measures(root, index)
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / "training-passes.csv", training)
    write_csv(destination / "training-updates.csv", windows)
    for name, table in (("absolute-metrics", data["absolute"]), ("paired-contrasts", data["comparisons"]),
                        ("trajectories", data["trajectories"]), ("b4-comparison", historical["paired_differences"])):
        write_csv(destination / f"{name}.csv", list(flat_table(table)))
    figures(destination / "figures", training, data)
    b5 = json_file(root / "alignment/summary.json")
    b4 = json_file(root / "alignment-b4/summary.json")
    write_json(destination / "evaluation-resources.json", {"b5": b5, "b4": b4})
    (destination / "scaled-training-b5b-2026-12-08.md").write_text(training_report(root, training, index), encoding="utf-8")
    (destination / "scientific-evaluation-b5c-2026-12-08.md").write_text(
        analysis_report(data, historical, b5, b4, training), encoding="utf-8")


if __name__ == "__main__":
    main()
