"""Independent clean timing and forward profiling for frozen M0 validation."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import GenerationConfig

from decoding import cached
from decoding.optimized import decode
from models.prepare_models import ROOT, prepare_models
from models.runtime import load_role, runtime_options

DATA = ROOT / "configs/b7b/validation.jsonl"
METHODS = [("AR", 0)] + [(f"V{i}", k) for k in (1, 4, 8) for i in range(5)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sample_id"], row["variant"], row["k"]].append(row)
    output = []
    for (sample, variant, k), group in groups.items():
        def total(key, method=variant, length=k):
            return sum(r.get(key, 0) for r in groups[sample, method, length])

        n = len(group)
        tokens = sum(len(r["token_ids"]) for r in group)
        rounds = total("verification_rounds")
        item = dict(sample_id=sample, variant=variant, k=k, context=group[0]["context"],
                    workload=group[0]["workload"], repeats=n,
                    peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in group),
                    decode_tokens_s=tokens/total("decode_seconds"),
                    terminal_ar_tokens=total("terminal_tokens")/n,
                    rounds_per_run=rounds/n,
                    accepted_per_round=total("accepted_tokens")/rounds if rounds else None,
                    committed_per_round=(tokens-total("terminal_tokens"))/rounds if rounds else None)
        for key in ("decode_seconds", "total_seconds"):
            item[key] = total(key)/n
            item[key+"_speedup_vs_AR"] = total(key, "AR", 0)/total(key)
            item[key+"_speedup_vs_V0"] = total(key, "V0", k)/total(key) if k else None
        output.append(item)
    return output


@torch.inference_mode()
def run_case(target, draft, ids, example, profile, repeats, offset):
    eos = target.generation_config.eos_token_id
    budget = example["budget"]
    policy = GenerationConfig(do_sample=False, use_cache=True, eos_token_id=eos,
                              pad_token_id=target.config.pad_token_id if target.config.pad_token_id is not None else 0,
                              max_new_tokens=budget)
    ref = target.generate(ids, attention_mask=torch.ones_like(ids),
                          generation_config=policy)[0, ids.shape[1]:].tolist()
    rows = []
    original = cached.ForwardProfiler.forward
    calls = []

    def record(self, model, ids, cache=None, count=1, phase="decode"):
        calls.append(dict(phase=phase, shape=list(ids.shape), logits=count,
                          past=cache.get_seq_length() if cache is not None else 0))
        return original(self, model, ids, cache, count, phase)

    def run(v, k, instrument=False):
        result = (decode(target, draft, ids, budget, k, eos, instrument, variant=v)
                  if k else cached.target_cached(target, ids, budget, eos, instrument))
        if result.token_ids != ref:
            raise AssertionError((example["sample_id"], v, k, ref, result.token_ids))
        return result

    for v, k in METHODS:
        run(v, k)
    for rep in range(repeats):
        shift = (offset + rep * 5) % len(METHODS)
        for v, k in METHODS[shift:] + METHODS[:shift]:
            calls = []
            if ids.is_cuda:
                torch.cuda.reset_peak_memory_stats()
            if profile:
                with patch.object(cached.ForwardProfiler, "forward", record):
                    result = run(v, k, True)
            else:
                result = run(v, k)
            row = dict(asdict(result), variant=v, k=k, repeat=rep, context=ids.shape[1],
                       sample_id=example["sample_id"], workload=example["workload"],
                       budget=budget, peak_allocated_bytes=torch.cuda.max_memory_allocated()
                       if ids.is_cuda else 0)
            if profile:
                row.update(calls=calls, forward_count=len(calls),
                           processed_tokens=sum(x["shape"][1] for x in calls))
            for rnd in row["rounds"]:
                rnd["committed"] = rnd["accepted"] + rnd["bonus"] + rnd["correction"]
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeats required")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device, precision = runtime_options("cuda", "float32")
    tokenizer, settings = prepare_models(weights="both", offline=True)
    target, draft = [load_role(settings, role, device, precision) for role in ("target", "draft")]
    for model in (target, draft):
        model.set_attn_implementation("sdpa")
    examples = [json.loads(line) for line in DATA.read_text(encoding="utf8").splitlines()]
    if not examples or len({x["sample_id"] for x in examples}) != len(examples):
        raise ValueError("Expected unique frozen examples")
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), DATA, ROOT/"configs/model-pair.json", ROOT/"models/runtime.py",
               ROOT/"models/prepare_models.py"] + [ROOT/"decoding"/f for f in
                                                   ("greedy.py", "cached.py", "optimized.py")]
    meta = dict(models=settings, torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), precision="float32", backend="sdpa",
                eos=target.generation_config.eos_token_id, profile=args.profile,
                warmup=1, repeats=args.repeats, batch_size=1,
                hashes={str(p.relative_to(ROOT)): digest(p) for p in sources})
    (args.output/"provenance.json").write_text(json.dumps(meta, indent=2))
    rows = []
    with (args.output/"runs.jsonl").open("x", encoding="utf8") as out:
        for index, example in enumerate(examples):
            if example["split"] != "validation":
                raise ValueError("Validation only")
            ids = tokenizer(example["prompt"], add_special_tokens=False,
                            return_tensors="pt")["input_ids"].to(device)
            if ids.shape[1] != example["context_tokens"]:
                raise ValueError("Frozen prompt length changed")
            batch = run_case(target, draft, ids, example, args.profile, args.repeats, index*3)
            for row in batch:
                print(json.dumps(row), file=out)
            out.flush()
            rows.extend(batch)
            print("Matched", example["sample_id"], flush=True)
    report = dict(all_output_equivalent=True, runs=len(rows), profile=args.profile)
    if not args.profile:
        report["paired"] = summary(rows)
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
