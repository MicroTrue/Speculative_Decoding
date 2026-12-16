"""Analyze paired FP32 B4-C validation scores with frozen source-group strata."""

import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

from data.dataset_manifest import sha256
from distillation.supervision_sources import json_file, json_lines, write_json


METHODS = ("M2", "M3", "M3-Random", "M4", "M5", "M-Entropy")
WORKLOADS = ("retrieval", "pg19", "ultrachat")
METRICS = ("kl", "tv", "top1", "teacher_top1_probability", "reference_top1")
BASELINE = ("M0", 0)
CONTRASTS = (("M2", "M0"), ("M3", "M2"), ("M3", "M3-Random"), ("M4", "M2"),
             ("M5", "M4"), ("M3", "M-Entropy"), ("M5", "M-Entropy"))
DRAWS, SEED = 2000, 42


def collect(path, index, index_sha256):
    source = path / "rows.jsonl"
    measured = json_file(path / "summary.json")
    provenance = json_file(path / "provenance.json")
    if (sha256(source) != measured["rows_sha256"] or measured["positions_per_variant"] != 5162
            or measured["examples"] != 34 or measured["variants"] != 19 or measured["rows"] != 34 * 19
            or provenance["checkpoint_index_sha256"] != index_sha256 or provenance["models"] != index["models"]
            or provenance["precision"] != "float32" or provenance["attention_backend"] != "sdpa"):
        raise ValueError("Alignment score hashes or frozen sample budgets differ")
    raw = defaultdict(list)
    for row in json_lines(source):
        raw[row["method"], row["passes"]].append(row)
    expected = {BASELINE: None, **{(entry["method"], entry["passes"]): entry["adapter_sha256"] for entry in index["checkpoints"]}}
    if raw.keys() != expected.keys():
        raise ValueError("Incomplete alignment score coverage")
    common_keys = ("dataset", "sample_id", "group_id", "context_category", "input_context_tokens", "distance_category", "teacher_all_correct",
                   "validation_manifest_sha256", "positions", "reference_ids", "raw_sensitivity", "quintile")
    frozen = [{key: row[key] for key in common_keys} for row in raw[BASELINE]]
    if len({(row["dataset"], row["sample_id"]) for row in frozen}) != 34:
        raise ValueError("Baseline is missing frozen examples or contains duplicates")
    variants = {}
    for key, rows in raw.items():
        if len(rows) != len(frozen) or any({field: row[field] for field in common_keys} != expected_row
                                         or row["checkpoint_sha256"] != expected[key] for row, expected_row in zip(rows, frozen)):
            raise ValueError(f"Alignment rows are not paired for {key}")
        for row in rows:
            if any(len(row[name]) != len(row["positions"]) for name in METRICS):
                raise ValueError("Metric rows do not match reference coordinates")
        values = np.array([[v for row in rows for v in row[name]] for name in METRICS], dtype=np.float64).T
        if (values.shape != (5162, len(METRICS)) or not np.isfinite(values).all() or np.any(values < 0)
                or np.any(values[:, 1:] > 1 + 1e-6)):
            raise ValueError(f"Nonfinite, out-of-range, or unaligned scores for {key}")
        variants[key] = values
    return frozen, variants, expected, measured


def stratum_groups(samples):
    strata = defaultdict(lambda: defaultdict(list))
    position_index = 0
    for name in ("all", *WORKLOADS):
        for q in range(1, 6):
            strata[f"sensitivity/{name}/Q{q}"]
    for row in samples:
        dataset = row["dataset"]
        group = dataset, row["group_id"]
        context = row["context_category"]
        tags = ["all", f"dataset/{dataset}", f"context/{dataset}/{context}"]
        if dataset == "retrieval":
            outcome = "correct" if row["teacher_all_correct"] else "incorrect"
            tags.extend((f"retrieval/distance/{row['distance_category']}", f"retrieval/teacher/{outcome}"))
            if context == "8192":
                tags.append(f"retrieval/distance-at-8192/{row['distance_category']}")
        if dataset in ("retrieval", "pg19") and int(context) >= 4096:
            tags.append("long/4096-plus")
        if dataset == "ultrachat":
            tags.append("short-retention/ultrachat")
        for q in row["quintile"]:
            for tag in (*tags, f"sensitivity/{dataset}/Q{q}", f"sensitivity/all/Q{q}"):
                strata[tag][group].append(position_index)
            position_index += 1
    return dict(sorted(strata.items()))


def cluster_draws(groups, draws=DRAWS, seed=SEED):
    """Keep workload group counts fixed when bootstrapping pooled strata."""
    rng = np.random.default_rng(seed)
    multiplicity = np.zeros((draws, len(groups)), dtype=np.float64)
    for workload in sorted({entry[0] for entry in groups}):
        members = [i for i, group in enumerate(groups) if group[0] == workload]
        count = len(members)
        multiplicity[:, members] = rng.multinomial(count, np.full(count, 1 / count), size=draws)
    return multiplicity


class Stratum:
    def __init__(self, members):
        self.groups = tuple(sorted(members))
        self.indices = [np.asarray(members[key], dtype=int) for key in self.groups]
        self.counts = np.asarray([len(index) for index in self.indices])
        # Intervals need at least one workload whose groups can vary.
        varying = len(self.groups) > len({entry[0] for entry in self.groups})
        self.draws = cluster_draws(self.groups) if varying else None

    def summarize(self, matrix):
        n, count = len(self.groups), int(self.counts.sum())
        if not count:
            absent = {key: {"token_weighted": None, "group_balanced": None, "token_ci95": None, "group_ci95": None} for key in METRICS}
            return {"groups": n, "positions": count, "metrics": absent}
        sums = np.array([matrix[index].sum(axis=0) for index in self.indices])
        means = sums / self.counts[:, None]
        pooled = sums.sum(axis=0) / count
        macro = means.mean(axis=0)
        token_ci = group_ci = None
        if self.draws is not None:
            token_ci = np.percentile((self.draws @ sums) / (self.draws @ self.counts)[:, None], [2.5, 97.5], axis=0)
            group_ci = np.percentile(self.draws @ means / n, [2.5, 97.5], axis=0)
        return {"groups": n, "positions": count, "metrics": {key: {"token_weighted": float(pooled[j]),
                "group_balanced": float(macro[j]), "token_ci95": token_ci[:, j].tolist() if token_ci is not None else None,
                "group_ci95": group_ci[:, j].tolist() if group_ci is not None else None} for j, key in enumerate(METRICS)}}


def improvement(candidate, control):
    change = candidate - control
    change[:, :2] *= -1
    return change


def add_relative(change, control):
    for name, metrics in change["metrics"].items():
        for key in ("token_weighted", "group_balanced"):
            denominator = control["metrics"][name][key]
            metrics[key + "_relative_percent"] = 100 * metrics[key] / abs(denominator) if denominator else None
    return change


def high_minus_low(change, low, high):
    """Joint resampling for the Q5 minus Q1 incremental KL benefit."""
    groups = sorted(low.keys() | high.keys())
    n = np.array([[len(members.get(group, ())) for group in groups] for members in (low, high)])
    sums = np.array([[change[np.asarray(members.get(group, ()), dtype=int), 0].sum() for group in groups]
                     for members in (low, high)])
    counts = n.sum(axis=1)
    output = {"low_positions": int(counts[0]), "high_positions": int(counts[1]), "groups_in_both": int(np.all(n > 0, axis=0).sum()),
              "token_weighted": None, "group_balanced": None, "token_ci95": None, "group_ci95": None, "valid_bootstrap_draws": 0}
    if not np.all(counts):
        return output
    has_bin = n > 0
    means = np.divide(sums, n, out=np.zeros_like(sums), where=has_bin)
    output["token_weighted"] = float(np.diff(sums.sum(axis=1) / counts)[0])
    output["group_balanced"] = float(np.diff(means.sum(axis=1) / has_bin.sum(axis=1))[0])
    if min(has_bin.sum(axis=1)) >= 2 and len(groups) > len({g[0] for g in groups}):
        d = cluster_draws(groups)
        den = d @ n.T
        ok = np.all(den > 0, axis=1)
        output["valid_bootstrap_draws"] = int(ok.sum())
        if ok.any():
            pooled = ((d @ sums.T)[ok] / den[ok])
            macro = (d @ means.T)[ok] / (d @ has_bin.T)[ok]
            output["token_ci95"] = np.percentile(pooled[:, 1] - pooled[:, 0], [2.5, 97.5]).tolist()
            output["group_ci95"] = np.percentile(macro[:, 1] - macro[:, 0], [2.5, 97.5]).tolist()
    return output


def label(key):
    return key[0] if key == BASELINE else f"{key[0]}@{key[1]}"


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def alignment_table(samples, absolute, hashes, pair):
    for tag, result in absolute["M0"].items():
        if not tag.startswith("context/"):
            continue
        _, dataset, context = tag.split("/", 2)
        digest, = {r["validation_manifest_sha256"] for r in samples if r["dataset"] == dataset}
        for key, checkpoint in hashes.items():
            row = absolute[label(key)][tag]
            yield {"method": key[0], "checkpoint_fingerprint": checkpoint or pair["draft"]["revision"],
                   "fingerprint_kind": "adapter_sha256" if checkpoint else "base_revision", "training_passes": key[1],
                   "dataset": dataset, "context_category": context, "validation_manifest_sha256": digest,
                   "positions": row["positions"], "source_groups": row["groups"],
                   **{f"{metric}_{kind}": value[kind] for metric, value in row["metrics"].items() for kind in ("token_weighted", "group_balanced")}}


def position_effects(path, samples, variants, hashes):
    with gzip.open(path, "xt", newline="", encoding="utf-8") as handle:
        fields = ("method", "passes", "checkpoint_sha256", "dataset", "sample_id", "position", "quintile",
                  "delta_kl_vs_m0", "delta_dependency_vs_m2")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, values in variants.items():
            if key == BASELINE:
                continue
            incremental = variants[("M2", key[1])] if key[0] == "M3" else None
            i = 0
            for row in samples:
                for position, q in zip(row["positions"], row["quintile"]):
                    writer.writerow(dict(zip(fields, (key[0], key[1], hashes[key], row["dataset"], row["sample_id"], position, q,
                                                       variants[BASELINE][i, 0] - values[i, 0],
                                                       incremental[i, 0] - values[i, 0] if incremental is not None else None))))
                    i += 1


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    index = json_file(args.checkpoint_index)
    samples, variants, hashes, measured = collect(args.alignment, index, sha256(args.checkpoint_index))
    strata = stratum_groups(samples)
    summaries = {tag: Stratum(groups) for tag, groups in strata.items()}
    absolute = {label(key): {tag: st.summarize(values) for tag, st in summaries.items()} for key, values in variants.items()}
    comparisons = {}

    def paired(candidate, control, selected):
        key = f"{label(candidate)} vs {label(control)}"
        delta = improvement(variants[candidate], variants[control])
        prior = absolute[label(control)]
        comparisons[key] = {tag: add_relative(summaries[tag].summarize(delta), prior[tag]) for tag in selected}

    interactions = {}
    for passes in (1, 3, 5):
        for method in METHODS:
            paired((method, passes), BASELINE, strata)
        for a, b in CONTRASTS:
            paired((a, passes), BASELINE if b == "M0" else (b, passes), strata)
        for method in METHODS[1:]:
            key = f"{label((method, passes))} vs {label(('M2', passes))}"
            if key not in comparisons:
                paired((method, passes), ("M2", passes), [tag for tag in strata if tag.startswith("context/ultrachat/")
                                                          or tag in ("short-retention/ultrachat", "long/4096-plus")])
        delta = improvement(variants[("M3", passes)], variants[("M2", passes)])
        interactions[str(passes)] = {dataset: high_minus_low(delta, strata[f"sensitivity/{dataset}/Q1"], strata[f"sensitivity/{dataset}/Q5"])
                                    for dataset in ("all", *WORKLOADS)}
    for method in METHODS:
        for later, earlier in ((3, 1), (5, 3)):
            paired((method, later), (method, earlier), strata)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "results.json", {"absolute": absolute, "contrasts": comparisons, "q5_minus_q1_m3_vs_m2": interactions,
               "scoring": measured, "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "source group", "stratified_by": "workload"},
               "positive_improvement": {"kl": "baseline minus candidate", "tv": "baseline minus candidate", "proportions": "candidate minus baseline"}})
    write_csv(args.output / "member-a-alignment.csv", list(alignment_table(samples, absolute, hashes, index["models"])))
    position_effects(args.output / "position-effects.csv.gz", samples, variants, hashes)
    overview = ("all", "dataset/retrieval", "dataset/pg19", "dataset/ultrachat", "long/4096-plus", "short-retention/ultrachat")
    write_json(args.output / "summary.json", {"scoring": measured, "q5_minus_q1_m3_vs_m2": interactions,
               "absolute": {method: {tag: values[tag] for tag in overview} for method, values in absolute.items()},
               "primary_contrasts": {f"{a}@5 vs {b + '@5' if b != 'M0' else b}":
                   {tag: comparisons[f"{a}@5 vs {b + '@5' if b != 'M0' else b}"][tag] for tag in overview}
                   for a, b in CONTRASTS}})
    print(f"Analyzed {len(variants)} variants across {len(strata)} strata and {len(comparisons)} paired comparisons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--checkpoint-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
