"""Summarize paired contrasts and sensitivity alignment from saved answer scores."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from analysis.answer_mismatch import paired_family_interval


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def diagnostics(rows):
    families = defaultdict(dict)
    for row in rows:
        families[row["pair_id"]][(row["target_context_tokens"], row["target_dependency_distance"])] = row
    contrasts = {}
    correct_contrasts = {}
    comparisons = {
        "length_8192_minus_1024_near": ((8192, 128), (1024, 128)),
        "distance_4096_minus_128_at_8192": ((8192, 4096), (8192, 128)),
        "distance_7168_minus_128_at_8192": ((8192, 7168), (8192, 128)),
    }
    for name, (far, near) in comparisons.items():
        differences = [{"pair_id": family, "metrics": {
            key: cells[far]["metrics"][key] - cells[near]["metrics"][key]
            for key in ("draft_teacher_kl", "draft_teacher_token_agreement",
                        "teacher_all_tokens_correct_teacher_forced", "evidence_minus_irrelevant_kl")}}
            for family, cells in families.items() if far in cells and near in cells]
        contrasts[name] = {key: paired_family_interval(differences, key) for key in differences[0]["metrics"]}
        correct_families = {family for family, cells in families.items()
                            if far in cells and near in cells
                            and cells[far]["metrics"]["teacher_all_tokens_correct_teacher_forced"]
                            and cells[near]["metrics"]["teacher_all_tokens_correct_teacher_forced"]}
        correct_differences = [row for row in differences if row["pair_id"] in correct_families]
        correct_contrasts[name] = {
            key: paired_family_interval(correct_differences, key) for key in differences[0]["metrics"]
        } if correct_differences else {}
    local_keys = sorted(rows[0]["local"])
    alignment = {}
    for key in local_keys:
        family_tokens = defaultdict(lambda: [[], [], []])
        for row in rows:
            local_kl = row["local"][key]["per_token_kl"]
            draft_kl = row["draft"]["per_token_kl"]
            disagreement = [float(not agree) for agree in row["draft_teacher_token_agree"]]
            for output, values in zip(family_tokens[row["pair_id"]], (local_kl, draft_kl, disagreement)):
                output.extend(values)
        arrays = [tuple(np.array(values) for values in group) for group in family_tokens.values()]
        all_x, all_y, all_z = [np.concatenate([group[index] for group in arrays]) for index in range(3)]
        intervals = [[], []]
        rng = np.random.default_rng(42)
        for _ in range(2000):
            selected = rng.integers(len(arrays), size=len(arrays))
            x, y, z = [np.concatenate([arrays[index][axis] for index in selected]) for axis in range(3)]
            for values, other in zip(intervals, (y, z)):
                value = correlation(x, other)
                if value is not None:
                    values.append(value)
        alignment[key] = {
            "pearson_with_draft_kl": correlation(all_x, all_y),
            "pearson_with_draft_kl_ci95": np.quantile(intervals[0], [0.025, 0.975]).tolist() if intervals[0] else None,
            "pearson_with_draft_disagreement": correlation(all_x, all_z),
            "pearson_with_draft_disagreement_ci95": np.quantile(intervals[1], [0.025, 0.975]).tolist() if intervals[1] else None,
            "answer_tokens": len(all_x), "families": len(family_tokens),
        }
    position_alignment = {}
    centered_alignment = {}
    for key in local_keys:
        all_x, all_y, all_z = [], [], []
        position_alignment[key] = {}
        for position in range(max(row["answer_token_count"] for row in rows)):
            selected_rows = [row for row in rows if row["answer_token_count"] > position]
            x = np.array([row["local"][key]["per_token_kl"][position] for row in selected_rows])
            y = np.array([row["draft"]["per_token_kl"][position] for row in selected_rows])
            z = np.array([float(not row["draft_teacher_token_agree"][position]) for row in selected_rows])
            position_alignment[key][str(position)] = {
                "tokens": len(x), "pearson_with_draft_kl": correlation(x, y),
                "pearson_with_draft_disagreement": correlation(x, z)}
            all_x.extend(x - x.mean())
            all_y.extend(y - y.mean())
            all_z.extend(z - z.mean())
        centered_alignment[key] = {
            "pearson_with_draft_kl": correlation(all_x, all_y),
            "pearson_with_draft_disagreement": correlation(all_x, all_z),
            "interpretation": "Each variable is centered within its answer-token position; descriptive, no confidence interval."}
    return {"paired_contrasts": contrasts, "paired_contrasts_teacher_correct_both": correct_contrasts,
            "per_token_alignment": alignment, "alignment_by_answer_position": position_alignment,
            "alignment_after_centering_answer_positions": centered_alignment,
            "caveats": ["Exploratory validation correlations; no causal or speedup claims.",
                        "Teacher-forced top-1 disagreement is a rejection proxy, not measured speculative acceptance.",
                        "Intervals use 2000 complete-family bootstrap resamples, seed 42."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-name", default="diagnostics.json")
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name:
        raise ValueError("output-name must be a filename")
    output_path = args.run_dir / args.output_name
    if output_path.exists():
        raise FileExistsError("Refusing to overwrite previous diagnostics")
    rows = [json.loads(line) for line in (args.run_dir / "rows.jsonl").read_text().splitlines()]
    result = diagnostics(rows)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
