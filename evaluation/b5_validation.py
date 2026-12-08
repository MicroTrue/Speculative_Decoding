"""Reduce future B5-B FP32 alignment rows using the frozen B5-A3 protocol."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from analysis.sensitivity_report import read_run
from data.dataset_manifest import sha256
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, write_json
from evaluation.b4c_statistics import (
    BASELINE, METRICS, Stratum, add_relative, alignment_table, high_minus_low, improvement, stratum_groups, write_csv,
)


def frozen_observations(protocol, score_root):
    for workload, dataset in protocol["datasets"].items():
        source = next(item for item in protocol["score_sources"] if item["dataset"] == workload)
        run = score_root / "validation" / workload
        meta, rows = read_run(run)
        if (sha256(run / "summary.json") != source["summary_sha256"] or meta["dataset_manifest_sha256"] != dataset["manifest_sha256"]
                or meta["dataset_payload_sha256"] != dataset["payload_sha256"] or meta["configuration"]["split"] != "validation"
                or len(rows) != dataset["examples"] or meta["scored_positions"] != dataset["supervised_positions"]):
            raise ValueError("B5 validation scores differ from their frozen sources")
        for row in rows:
            if row["dataset"] != workload:
                raise ValueError("Different scored validation workload")
            context = row["context_category"]
            raw = row["local"][DEFAULT_WINDOW]["kl"]
            sample = {"dataset": workload, "sample_id": row["sample_id"], "group_id": row["group_id"],
                            "context_category": "–".join(map(str, context)) if isinstance(context, list) else str(context),
                            "input_context_tokens": row["context_tokens"], "distance_category": row["target_dependency_distance"],
                            "teacher_all_correct": row["all_tokens_correct_teacher_forced"],
                            "validation_manifest_sha256": dataset["manifest_sha256"], "positions": row["prediction_positions"],
                            "reference_ids": row["reference_token_ids"], "raw_sensitivity": raw,
                            "quintile": (np.searchsorted(protocol["raw_training_quintile_edges"][workload], raw, side="left") + 1).tolist()}
            yield sample, row


def frozen_samples(protocol, score_root):
    return [sample for sample, _ in frozen_observations(protocol, score_root)]


def collect(samples, records, expected):
    coordinates, total = {}, 0
    for sample in samples:
        key = sample["dataset"], sample["sample_id"]
        if key in coordinates or not sample["positions"]:
            raise ValueError("Duplicate or empty frozen validation sample")
        limit = total + len(sample["positions"])
        coordinates[key] = sample, slice(total, limit)
        total = limit
    values = {variant: np.empty((total, len(METRICS))) for variant in expected}
    seen = defaultdict(set)
    for row in records:
        variant, key = (row["method"], row["passes"]), (row["dataset"], row["sample_id"])
        if variant not in expected or key not in coordinates or key in seen[variant] or row["checkpoint_sha256"] != expected[variant]:
            raise ValueError("Missing, duplicated or mismatched B5 checkpoint/sample fingerprint")
        sample, span = coordinates[key]
        if any(row[k] != v for k, v in sample.items()) or any(len(row[name]) != len(sample["positions"]) for name in METRICS):
            raise ValueError("Alignment rows differ from frozen B5 coordinates or strata")
        values[variant][span] = np.array([row[name] for name in METRICS], dtype=np.float64).T
        seen[variant].add(key)
    for variant, matrix in values.items():
        if (seen[variant] != coordinates.keys() or not np.isfinite(matrix).all() or np.any(matrix < 0)
                or np.any(matrix[:, 1:] > 1 + 1e-6)):
            raise ValueError("Incomplete or invalid B5 alignment scores")
    return values


def stratify(samples):
    groups = stratum_groups(samples)
    groups["natural-text/pg19-plus-ultrachat"] = {**groups["dataset/pg19"], **groups["dataset/ultrachat"]}
    return groups


def paired_effect(stratum, difference, control, absolute_control):
    result = add_relative(stratum.summarize(difference), absolute_control)
    if stratum.draws is None:
        return result
    delta_sum = np.array([difference[index].sum(axis=0) for index in stratum.indices])
    control_sum = np.array([control[index].sum(axis=0) for index in stratum.indices])
    counts = stratum.counts[:, None]
    for kind, delta, baseline in (
        ("token", delta_sum, control_sum),
        ("group", delta_sum / counts, control_sum / counts),
    ):
        sampled_delta = stratum.draws @ delta
        sampled_control = stratum.draws @ baseline
        for i, name in enumerate(METRICS):
            valid = sampled_control[:, i] != 0
            ratios = 100 * sampled_delta[valid, i] / abs(sampled_control[valid, i])
            result["metrics"][name][f"{kind}_relative_ci95"] = np.percentile(ratios, (2.5, 97.5)).tolist() if valid.any() else None
            result["metrics"][name][f"{kind}_relative_valid_draws"] = int(valid.sum())
    return result


def run(args):
    study = json_file(args.plan / "experiments.json")
    path = args.plan / "validation.json"
    protocol = json_file(path)
    index = json_file(args.checkpoint_index)
    rows_file = args.alignment / "rows.jsonl"
    meta = json_file(args.alignment / "provenance.json")
    completion = json_file(args.alignment / "summary.json")
    if (protocol["bootstrap"] != {"unit": "source group", "draws": 2000, "seed": 42, "confidence_level": 0.95,
                                  "paired": True, "stratified_by_workload": True, "report_token_weighted_and_group_balanced": True}
            or sha256(path) != study["input_fingerprints"]["validation.json"] or index["models"] != study["models"]
            or meta["models"] != index["models"] or meta["validation_sha256"] != sha256(path)
            or meta["precision"] != "float32" or meta["attention_backend"] != "sdpa" or meta["tf32_enabled"] is not False
            or meta["checkpoint_index_sha256"] != sha256(args.checkpoint_index) or completion["rows_sha256"] != sha256(rows_file)):
        raise ValueError("Alignment provenance differs from the preregistered B5 protocol")
    expected = {BASELINE: None}
    for entry in index["checkpoints"]:
        key = entry["method"], entry["passes"]
        if key in expected or entry["validation_status"] != "passed" or len(entry["adapter_sha256"]) != 64:
            raise ValueError("Duplicate or unaudited B5 checkpoint")
        expected[key] = entry["adapter_sha256"]
    if set(expected) != {BASELINE, *((m, p) for m in study["methods"] for p in protocol["trajectory_passes"])}:
        raise ValueError("The four methods must cover all three frozen passes")
    samples = frozen_samples(protocol, args.supervision_root / "scores")
    if (len(samples) != completion["examples"] or sum(len(r["positions"]) for r in samples) != completion["positions_per_variant"]
            or completion["variants"] != len(expected) or completion["rows"] != len(samples) * len(expected)):
        raise ValueError("The scored B5 cohort differs from the frozen validation budget")
    with rows_file.open(encoding="utf-8") as stream:
        scores = collect(samples, (json.loads(line) for line in stream if line.strip()), expected)
    groups = stratify(samples)
    if (len(samples), sum(len(s["positions"]) for s in samples), len(groups["all"])) != (521, 57373, 140):
        raise ValueError("B5 validation example, position, or independent source-group counts differ")
    strata = {name: Stratum(members) for name, members in groups.items()}
    def variants(key):
        return key[0] if key == BASELINE else f"{key[0]}@{key[1]}"
    absolute = {variants(key): {name: st.summarize(values) for name, st in strata.items()} for key, values in scores.items()}
    comparisons, interactions = {}, {}
    for passes in protocol["trajectory_passes"]:
        for candidate, control in protocol["primary_pairs"]:
            a = candidate, passes
            b = BASELINE if control == "M0" else (control, passes)
            diff = improvement(scores[a], scores[b])
            comparisons[f"{variants(a)} vs {variants(b)}"] = {
                name: paired_effect(st, diff, scores[b], absolute[variants(b)][name]) for name, st in strata.items()}
        delta = improvement(scores["M3", passes], scores["M2", passes])
        interactions[str(passes)] = {name: high_minus_low(delta, groups[f"sensitivity/{name}/Q1"], groups[f"sensitivity/{name}/Q5"])
                                     for name in ("all", *protocol["datasets"])}
    trajectories = {}
    for method in study["methods"]:
        for later, earlier in ((2, 1), (3, 2), (3, 1)):
            a, b = (method, later), (method, earlier)
            diff = improvement(scores[a], scores[b])
            trajectories[f"{variants(a)} vs {variants(b)}"] = {
                name: paired_effect(st, diff, scores[b], absolute[variants(b)][name]) for name, st in strata.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "report-data.json", {"primary_pass": protocol["primary_checkpoint_pass"], "absolute": absolute,
               "comparisons": comparisons, "q5_minus_q1": interactions, "trajectories": trajectories,
               "bootstrap": protocol["bootstrap"]})
    write_csv(args.output / "member-a-alignment.csv", list(alignment_table(samples, absolute, expected, index["models"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "supervision-root", "checkpoint-index", "alignment", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
