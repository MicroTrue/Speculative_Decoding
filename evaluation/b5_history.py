"""Compare B4 and B5 methods on the same frozen B4 held-out examples."""

import argparse
from pathlib import Path

import numpy as np

from data.dataset_manifest import sha256
from distillation.supervision_sources import json_file, json_lines, write_json
from evaluation.b4c_statistics import BASELINE, METRICS, Stratum, collect as collect_b4, improvement
from evaluation.b5_validation import collect, stratify


def run(args):
    protocol = json_file(args.plan / "validation.json")
    old_index = json_file(args.b4_index)
    samples, old, _, _ = collect_b4(args.b4_alignment, old_index, sha256(args.b4_index))
    meta = json_file(args.b5_alignment / "provenance.json")
    summary = json_file(args.b5_alignment / "summary.json")
    index = json_file(args.b5_index)
    rows = args.b5_alignment / "rows.jsonl"
    expected = {BASELINE: None, **{(row["method"], row["passes"]): row["adapter_sha256"] for row in index["checkpoints"]}}
    if (meta["models"] != index["models"] or meta["models"] != old_index["models"]
            or meta["validation_sha256"] != protocol["historical_b4_validation_sha256"]
            or meta["checkpoint_index_sha256"] != sha256(args.b5_index)
            or (meta["precision"], meta["attention_backend"], meta["tf32_enabled"]) != ("float32", "sdpa", False)
            or sha256(rows) != summary["rows_sha256"]):
        raise ValueError("B5 checkpoints were not scored against the unchanged B4 protocol")
    new = collect(samples, json_lines(rows), expected)
    strata = {name: Stratum(members) for name, members in stratify(samples).items()}
    methods = tuple(sorted({name for name, passes in expected if passes == 3}))
    absolute = {
        f"{stage}/{method}@{passes}": {name: st.summarize(matrix) for name, st in strata.items()}
        for stage, scores in (("B4", old), ("B5", new))
        for (method, passes), matrix in scores.items() if method in methods or method == "M0"
    }
    differences = {}
    for passes in (1, 3):
        for method in methods:
            delta = improvement(new[method, passes], old[method, passes])
            differences[f"{method}@{passes} B5 vs B4"] = {name: st.summarize(delta) for name, st in strata.items()}
        for candidate, control in protocol["primary_pairs"]:
            control_key = BASELINE if control == "M0" else (control, passes)
            delta = improvement(new[candidate, passes], new[control_key]) - improvement(old[candidate, passes], old[control_key])
            differences[f"{candidate} vs {control} at pass {passes}, B5 minus B4"] = {
                name: st.summarize(delta) for name, st in strata.items()}
    baseline_drift = np.max(np.abs(new[BASELINE] - old[BASELINE]), axis=0)
    write_json(args.output, {
        "b4_validation_sha256": meta["validation_sha256"],
        "max_abs_baseline_drift": dict(zip(METRICS, baseline_drift.tolist())),
        "b4_alignment_sha256": sha256(args.b4_alignment / "rows.jsonl"), "b5_alignment_sha256": sha256(rows),
        "absolute": absolute, "paired_differences": differences,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("plan", "b4-index", "b4-alignment", "b5-index", "b5-alignment", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
