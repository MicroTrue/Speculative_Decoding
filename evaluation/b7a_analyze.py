"""Paired per-request estimates from M0 benchmark runs, plus optional profiles."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def estimate(ar, spec, k, phases=None):
    n = ar["output_tokens"]
    r = spec["verification_rounds"]
    p = spec["proposed_tokens"]
    a = ar["decode_seconds"] / n
    cost = spec["decode_seconds"] / r
    extra = spec["prefill_seconds"] - ar["prefill_seconds"]
    result = dict(ar_s_per_output=a, round_s=cost, acceptance=spec["accepted_tokens"]/p,
                  accepted_per_round=spec["accepted_tokens"]/r, committed_per_round=n/r,
                  proposals_per_round=p/r, break_even_committed=cost/a,
                  fixed_cost_perfect_ceiling=(k+1)*a/cost,
                  observed_decode_speedup=n*a/(r*cost),
                  extra_prefill_s=extra, extra_decode_s=r*cost-n*a,
                  spec_prefill_share=spec["prefill_seconds"]/spec["total_seconds"],
                  e2e_speedup=ar["total_seconds"]/spec["total_seconds"],
                  equal_prefill_speedup=ar["total_seconds"]/(ar["prefill_seconds"]+r*cost))
    if phases:
        d = phases.get("draft_decode", 0.) / p
        v = phases["target_verify"] / r
        result.update(draft_s_per_proposal=d, verify_s_per_round=v,
                      target_prefill_s=phases["target_prefill"],
                      draft_prefill_s=phases["draft_prefill"],
                      forward_only_estimate=n*a/(r*(v+d*p/r)),
                      full_block_forward_ceiling=(k+1)*a/(v+k*d),
                      full_block_break_even=(v+k*d)/a)
    return result


def rows(path):
    with path.open(encoding="utf8") as handle:
        for line in handle:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    meta = json.loads((root/"summary.json").read_text())
    if meta["variant"] != "M0" or not meta["all_output_equivalent"]:
        raise ValueError("Expected a completed, equivalent M0 run")
    profiles = root/"profiles.jsonl"
    phases = {(x["sample_id"], x["method"]): x["forward_seconds"]
              for x in rows(profiles)} if profiles.exists() else {}
    groups = defaultdict(dict)
    for x in rows(root/"runs.jsonl"):
        groups[x["sample_id"], x["method"]][x["repeat"]] = x
    for (sample, method), repeats in groups.items():
        if method == "target":
            continue
        base = groups[sample, "target"]
        if base.keys() != repeats.keys() or len(base) != meta["repeats"]:
            raise ValueError("Unpaired repeats")
        for i, x in repeats.items():
            if base[i]["token_ids"] != x["token_ids"] or x["rounds"] != repeats[0]["rounds"]:
                raise ValueError("Unstable tokens or rounds")
        def average(group):
            return dict(group[0], **{key: mean(row[key] for row in group.values())
                                     for key in ("prefill_seconds", "decode_seconds", "total_seconds")})
        spec = average(repeats)
        result = estimate(average(base), spec, int(method[6:]), phases.get((sample, method)))
        print(json.dumps(dict(result, sample_id=sample, method=method, family=spec["pair_id"],
                              workload=spec["workload"], context=spec["context_tokens"],
                              outputs=spec["output_tokens"])))


if __name__ == "__main__":
    main()
