"""Phase B2-C analysis of frozen training scores and diagnostic weight allocations."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

from analysis.supervision_report import group_correlation, read_mismatch, residuals
from data.dataset_manifest import sha256
from distillation.sensitivity_weights import (
    PRIMARY, dependency_weights, effective_sample_size, fit_statistics, normalize,
)
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, load_sources, write_json
from models.prepare_models import MODEL_CONFIG


PERCENTAGES = (50, 25, 20, 10, 5)
OUTCOMES = ("sensitivity", "kl", "tv", "disagreement", "draft_probability", "entropy", "context_tokens")
TARGETS = ("kl", "tv", "disagreement")


def intervals(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return np.quantile(values, (0.025, 0.975)).tolist() if len(values) else None


def finite(value):
    return float(value) if np.isfinite(value) else None


def ties_quantiles(values, groups):
    """Right-closed bins with all equal values on the same side of a boundary."""
    cutoffs = np.quantile(values, np.arange(1, groups) / groups)
    return np.searchsorted(cutoffs, values, side="left") + 1, cutoffs.tolist()


def cluster_layout(groups, draws, seed):
    distinct, group_ids = np.unique(groups, return_inverse=True)
    sampled = np.random.default_rng(seed).integers(len(distinct), size=(draws, len(distinct)))
    counts = np.array([np.bincount(row, minlength=len(distinct)) for row in sampled])
    return group_ids, counts, sampled


def divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b != 0)


def bucket(data, mask, layout):
    group_ids, sampled_counts, _ = layout
    n = sampled_counts.shape[1]
    count = np.bincount(group_ids[mask], minlength=n)
    present = count > 0
    represented_groups = int(present.sum())
    result = {"positions": int(mask.sum()), "groups": represented_groups, "metrics": {},
              "sensitivity_range": [float(data["sensitivity"][mask].min()),
                                    float(data["sensitivity"][mask].max())] if mask.any() else None}
    bootstrap_n = sampled_counts @ count
    bootstrap_groups = sampled_counts @ present
    baselines = np.bincount(group_ids, weights=data["disagreement"], minlength=n)
    overall_counts = np.bincount(group_ids, minlength=n)
    for key in OUTCOMES:
        sums = np.bincount(group_ids[mask], weights=data[key][mask], minlength=n)
        means = divide(sums, count)
        token_boot = divide(sampled_counts @ sums, bootstrap_n)
        group_boot = divide(sampled_counts @ np.nan_to_num(means), bootstrap_groups)
        result["metrics"][key] = {
            "token": float(sums.sum() / count.sum()) if mask.any() else None,
            "balanced": float(means[present].mean()) if mask.any() else None,
            "token_ci95": intervals(token_boot) if represented_groups > 1 else None,
            "balanced_ci95": intervals(group_boot) if represented_groups > 1 else None,
        }
        if key == "disagreement":
            baseline = baselines.sum() / overall_counts.sum()
            balanced_baseline = (baselines / overall_counts).mean()
            result["enrichment"] = {
                "token": float(sums.sum() / count.sum() / baseline) if mask.any() and baseline else None,
                "balanced": float(means[present].mean() / balanced_baseline)
                if mask.any() and balanced_baseline else None,
                "token_ci95": intervals(divide(token_boot, divide(sampled_counts @ baselines,
                                                                sampled_counts @ overall_counts)))
                if represented_groups > 1 else None,
                "balanced_ci95": intervals(divide(group_boot, divide(sampled_counts @ (baselines / overall_counts),
                                                                     sampled_counts.sum(axis=1))))
                if represented_groups > 1 else None,
            }
    return result


def curves(scores, target):
    """Tie-aware empirical ROC and stepwise average precision."""
    order = np.argsort(-scores, kind="stable")
    scores, target = scores[order], target[order].astype(bool)
    positives = int(target.sum())
    if positives == 0 or positives == len(target):
        return None
    cut = np.r_[np.flatnonzero(np.diff(scores) != 0), len(target) - 1]
    tp = np.cumsum(target)[cut]
    fp = (cut + 1) - tp
    tpr, fpr = np.r_[0, tp / positives], np.r_[0, fp / (len(target) - positives)]
    precision = np.r_[1, tp / (cut + 1)]
    auroc = np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5)
    ap = np.sum(np.diff(tpr) * precision[1:])
    return {"auroc": float(auroc), "average_precision": float(ap),
            "fpr": fpr.tolist(), "recall": tpr.tolist(), "precision": precision.tolist()}


def pearson(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / np.sqrt((x @ x) * (y @ y)))


def relations(signal, outcomes):
    rank = rankdata(signal)
    result = {}
    for key in TARGETS:
        y = outcomes[key]
        result[f"{key}_pearson"] = pearson(signal, y)
        result[f"{key}_spearman"] = pearson(rank, rankdata(y))
        result[f"{key}_kendall_tau_b"] = float(kendalltau(signal, y, variant="b").statistic)
    prediction = curves(signal, outcomes["disagreement"])
    for key in ("auroc", "average_precision"):
        result[key] = prediction[key] if prediction else np.nan
    return result


def nonlinear(data, layout):
    inverse, counts, sampled = layout
    groups = [np.flatnonzero(inverse == i) for i in range(counts.shape[1])]
    output = {}
    for source in ("sensitivity", "entropy"):
        signal = data[source]
        outcomes = {key: data[key].astype(float) for key in TARGETS}
        point = relations(signal, outcomes)
        result = {key: {"value": finite(value), "ci95": None} for key, value in point.items()}
        if len(groups) > 1:
            boot = defaultdict(list)
            for draw in sampled:
                index = np.concatenate([groups[i] for i in draw])
                measured = relations(signal[index], {key: values[index] for key, values in outcomes.items()})
                for key, value in measured.items():
                    boot[key].append(value)
            for key, values in boot.items():
                result[key]["ci95"] = intervals(values)
        output[source] = {"metrics": result, "curves": curves(signal, outcomes["disagreement"])}
    return {"prevalence": float(data["disagreement"].mean()), "predictors": output}


def controlled(data, layout, dataset, seed):
    entropy_groups, cutoffs = ties_quantiles(data["entropy"], 3)
    positions = data["position"] + 1
    endings = [1, 4, 8, 32, 128, 256, 512, np.inf] if dataset == "retrieval" else [32, 128, 256, 512, np.inf]
    starts = [1] + [int(end) + 1 for end in endings[:-1]]
    ranges = [f"{lo}–{int(hi)}" if np.isfinite(hi) else f"{lo}+" for lo, hi in zip(starts, endings)]
    columns = {
        "context": data["context"], "entropy_tercile": entropy_groups,
        "response_position": np.array(ranges)[np.searchsorted(endings, positions, side="left")],
    }
    if dataset == "retrieval":
        columns["evidence_distance"] = data["distance"]
        columns["teacher_whole_answer_correct"] = data["whole_correct"]
    findings = {}
    for column, values in columns.items():
        findings[column] = {}
        for label in np.unique(values):
            mask = values == label
            summary = bucket(data, mask, layout)
            summary["sensitivity_correlations"] = {metric: group_correlation(
                data["sensitivity"][mask], data[metric][mask].astype(float), data["group"][mask],
                draws=len(layout[1]), seed=seed,
            ) for metric in TARGETS}
            findings[column][str(label)] = summary
    design = (data["position"], data["entropy"], data["context"])
    adjusted_x = residuals(data["sensitivity"], *design)
    return {"strata": findings, "entropy_cutoffs": cutoffs, "joint_adjusted": {
        metric: group_correlation(adjusted_x, residuals(data[metric].astype(float), *design), data["group"],
                                  draws=len(layout[1]), seed=seed) for metric in TARGETS
    }}


def by_dataset(data, draws, seed):
    output = {}
    for name in np.unique(data["dataset"]):
        selected = data["dataset"] == name
        values = {key: item[selected] for key, item in data.items()}
        layout = cluster_layout(values["group"], draws, seed)
        codes, cutoffs = ties_quantiles(values["sensitivity"], 5)
        top = {}
        for p in PERCENTAGES:
            threshold = float(np.quantile(values["sensitivity"], 1 - p / 100))
            mask = values["sensitivity"] >= threshold
            top[f"top_{p}"] = {"threshold": threshold, "achieved_fraction": float(mask.mean()),
                               **bucket(values, mask, layout)}
        if name == "pg19":
            mask = values["sensitivity"] >= 0.1
            top["kl_0.1"] = {"threshold": 0.1, "achieved_fraction": float(mask.mean()),
                             **bucket(values, mask, layout)}
        output[name] = {
            "all": bucket(values, np.ones(len(codes), dtype=bool), layout),
            "quintile_cutoffs": cutoffs,
            "quintiles": {f"Q{k}": bucket(values, codes == k, layout) for k in range(1, 6)},
            "high_sensitivity": top, "nonlinear": nonlinear(values, layout),
            "controlled": controlled(values, layout, name, seed),
        }
    return output


def weighting(data, normalized, permutation, index, alpha):
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid sensitivity alpha")
    target = float(alpha * normalized.sum())
    fit_rows = [{**row, "sensitivity": row["draft_kl"]} for row in index]
    fit = fit_statistics(fit_rows)
    mismatch, _ = normalize(data["kl"], data["dataset"], fit, "global", "linear", 95)
    alternatives = {}
    for name in ("tv", "disagreement"):
        counts = [len(row["positions"]) for row in index]
        start = np.r_[0, np.cumsum(counts)]
        rows = [{**row, "sensitivity": data[name][start[i]:start[i + 1]].astype(float).tolist()}
                for i, row in enumerate(index)]
        fit_alt = fit_statistics(rows)
        v, _ = normalize(data[name].astype(float), data["dataset"], fit_alt, "global", "linear", 95)
        alternatives[name] = (v, fit_alt["groups"]["all"]["raw"]["p95"])

    candidates = {"uniform": (np.zeros_like(normalized), 0.0), "sensitivity": (normalized, alpha),
                  "mismatch": match_mass(mismatch, target), "combined": match_mass(normalized * mismatch, target),
                  "random_sensitivity": (normalized[permutation], alpha)}
    result = {name: weight_diagnostics(dependency_weights(values, multiplier), multiplier, data)
              for name, (values, multiplier) in candidates.items()}
    extra = {}
    for key, (values, q) in alternatives.items():
        v, multiplier = match_mass(values, target)
        extra[key] = {"training_p95": q, **weight_diagnostics(dependency_weights(v, multiplier), multiplier, data)}
    return {"target_extra_mass": target, "draft_kl_training_p95": fit["groups"]["all"]["raw"]["p95"],
            "candidates": result, "diagnostic_alternatives": extra}


def match_mass(values, target):
    observed = float(values.sum())
    return values, target / observed if observed else 0.0


def weight_diagnostics(weights, alpha, data):
    extra = weights - 1
    mass = float(weights.sum())
    added = float(extra.sum())
    ess = effective_sample_size(weights)
    return {"alpha": alpha, "extra_mass": added, "ess": ess, "relative_ess": ess / len(weights),
            "weight_range": [float(weights.min()), float(weights.max())],
            "weighted_outcomes": {key: float(weights @ data[key] / mass) for key in TARGETS},
            "extra_outcomes": {key: float(extra @ data[key] / added) if added else None for key in TARGETS},
            "dataset_mass": {name: {
                "total_share": float(weights[data["dataset"] == name].sum() / mass),
                "extra_share": float(extra[data["dataset"] == name].sum() / added) if added else None,
            } for name in np.unique(data["dataset"])}}


def validated_data(args):
    identity, sources, examples = load_sources(args.run_dir, DEFAULT_WINDOW)
    expected = [item.index() for item in examples]
    if any(item["split"] != "train" for item in expected):
        raise ValueError("Diagnostic input must contain only the frozen training cohort")
    data, meta, rows = read_mismatch(args.mismatch_dir)
    weights = json_file(args.weights_dir / "weights.json")
    fit = json_file(args.normalization)
    cache = json_file(args.cache_dir / "spec.json")
    cache_complete = json_file(args.cache_dir / "manifest.json")
    if (meta["draft"] != json_file(MODEL_CONFIG)["draft"] or meta["score_configuration"] != identity
            or meta["dataset_sources"] != sources or fit["score_configuration"] != identity
            or fit["training_sources"] != sources or fit["fit_split"] != "train"
            or weights["sources"] != sources or weights["score_configuration"] != identity
            or weights["normalization_sha256"] != sha256(args.normalization)
            or meta["cache_spec_sha256"] != sha256(args.cache_dir / "spec.json")
            or cache_complete["spec_sha256"] != meta["cache_spec_sha256"]
            or meta["cache_manifest_sha256"] != sha256(args.cache_dir / "manifest.json")
            or cache["dataset_sources"] != sources or cache["score_configuration"] != identity):
        raise ValueError("Source, cache, model, or weighting provenance differs")
    for name, digest in weights["artifacts"].items():
        if sha256(args.weights_dir / name) != digest:
            raise ValueError(f"Weight artifact differs: {name}")
    if (json_file(args.weights_dir / "positions.json") != expected or len(rows) != len(expected)
            or len(cache["examples"]) != len(expected)
            or any({key: row[key] for key in item} != item or {key: cached[key] for key in item} != item
                   for row, cached, item in zip(rows, cache["examples"], expected))):
        raise ValueError("Sample, supervised-token position, or reference ID differs")
    context = []
    probability = []
    whole_correct = []
    for row, example in zip(rows, examples):
        count = len(row["positions"])
        context.extend([row["context_tokens"]] * count)
        probability.extend(row["draft_probability_at_teacher_argmax"])
        whole_correct.extend([example.scored["all_tokens_correct_teacher_forced"]] * count)
    data.update(context_tokens=np.asarray(context), draft_probability=np.asarray(probability),
                whole_correct=np.asarray(whole_correct))
    numeric = [data[key] for key in OUTCOMES]
    if any(item.shape != data["sensitivity"].shape or not np.isfinite(item).all() for item in numeric):
        raise ValueError("Draft values are invalid or misaligned")
    with np.load(args.weights_dir / "weights.npz", allow_pickle=False) as values:
        raw, normalized, permutation = (values[key] for key in ("raw", PRIMARY, "random_permutation"))
        recalculated, _ = normalize(data["sensitivity"], data["dataset"], fit, "global", "linear", 95)
        if (not np.array_equal(raw, data["sensitivity"]) or not np.array_equal(normalized, recalculated)
                or not np.array_equal(np.sort(permutation), np.arange(len(raw)))
                or not np.array_equal(values["dataset"][permutation], values["dataset"])
                or not np.array_equal(values["context"][permutation], values["context"])):
            raise ValueError("Existing sensitivities, weights, or permutation differ from frozen references")
    return data, rows, normalized, permutation, identity, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--mismatch-dir", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    if args.output_dir.exists():
        raise FileExistsError(f"Select a fresh analysis directory: {args.output_dir}")
    data, rows, normalized, permutation, identity, sources = validated_data(args)
    results = {
        "positions": len(data["sensitivity"]), "score_configuration": identity, "sources": sources,
        "normalization_sha256": sha256(args.normalization),
        "weights_sha256": sha256(args.weights_dir / "weights.json"),
        "mismatch_sha256": sha256(args.mismatch_dir / "manifest.json"),
        "cache_spec_sha256": sha256(args.cache_dir / "spec.json"),
        "bootstrap": {"seed": args.seed, "draws": args.draws,
                      "policy": "whole independent source group; thresholds fixed at observed cohort cuts"},
        "dataset": by_dataset(data, args.draws, args.seed),
        "weighting": weighting(data, normalized, permutation, rows, args.alpha),
    }
    from analysis.sensitivity_diagnostic_figures import render

    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "statistics.json", results)
    render(args.output_dir, results)
    print(f"Analyzed {results['positions']} aligned training positions and generated six figures.", flush=True)


if __name__ == "__main__":
    main()
