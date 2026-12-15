"""Single-threaded M0 diagnostic. Never use these instrumented runs for speed claims."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from transformers.cache_utils import Cache

from decoding import cached
from evaluation.benchmark import read_examples
from models.prepare_models import prepare_models
from models.runtime import load_role, runtime_options


def trace(call, device, updates=False):
    records = []
    active = None
    forward = cached.ForwardProfiler.forward
    crop = cached._crop
    update = Cache.update

    def mark():
        if device.type == "cpu":
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def measured(row, func, *args, **kwargs):
        start = mark()
        output = func(*args, **kwargs)
        records.append((row, start, mark()))
        return output

    def traced_forward(self, model, ids, cache=None, count=1, phase="decode"):
        nonlocal active
        active = dict(phase=phase, shape=list(ids.shape), logits=count,
                      past=cache.get_seq_length() if cache is not None else 0)
        output = measured(active, forward, self, model, ids, cache, count, phase)
        active["after"] = output.past_key_values.get_seq_length()
        active = None
        return output

    def traced_update(self, *args, **kwargs):
        return measured(dict(phase="update", parent=active["phase"]), update,
                        self, *args, **kwargs)

    def traced_crop(cache, length):
        row = dict(phase="crop", past=cache.get_seq_length(), requested=length)
        start = time.perf_counter()
        crop(cache, length)
        records.append((row, start, time.perf_counter()))
        row["after"] = cache.get_seq_length()

    with ExitStack() as stack:
        stack.enter_context(patch.object(cached.ForwardProfiler, "forward", traced_forward))
        stack.enter_context(patch.object(cached, "_crop", traced_crop))
        if updates:
            stack.enter_context(patch.object(Cache, "update", traced_update))
        result = call()  # production synchronizes before returning
    totals = {}
    calls = []
    for row, start, end in records:
        phase = row["phase"]
        seconds = (end - start if device.type == "cpu" or phase == "crop"
                   else start.elapsed_time(end) / 1000)
        if phase == "update":
            phase += "_" + row["parent"]
        else:
            calls.append(dict(row, seconds=seconds))
        totals[phase] = totals.get(phase, 0.) + seconds
    accounted = sum(totals.get(p, 0.) for p in
                    ("target_decode", "draft_decode", "target_verify", "crop"))
    for rnd in result.rounds:
        rnd["committed"] = rnd["accepted"] + rnd["bonus"] + rnd["correction"]
    rates = {}
    if result.verification_rounds:
        rates["verify_s_per_round"] = totals["target_verify"] / result.verification_rounds
        rates["draft_s_per_proposal"] = totals.get("draft_decode", 0.) / result.proposed_tokens
    elif result.token_ids:
        rates["ar_s_per_output"] = result.decode_seconds / len(result.token_ids)
        if len(result.token_ids) > 1:
            rates["ar_s_per_forward"] = totals["target_decode"] / (len(result.token_ids) - 1)
    return dict(asdict(result), calls=calls, seconds=totals, rates=rates,
                residual_decode_seconds=result.decode_seconds - accounted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--families", type=int, default=2)
    parser.add_argument("--updates", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device, dtype = runtime_options("cuda", "float32")
    tokenizer, settings = prepare_models(weights="both", offline=True)
    target, draft = [load_role(settings, role, device, dtype) for role in ("target", "draft")]
    for model in (target, draft):
        model.set_attn_implementation("sdpa")
    eos = target.generation_config.eos_token_id
    examples = read_examples(tokenizer, args.data, families=args.families)
    with args.output.open("x", encoding="utf8") as out:
        for example in examples:
            ids = tokenizer(example["prompt"], add_special_tokens=False,
                            return_tensors="pt")["input_ids"].to(device)
            if ids.shape[1] != example.get("context_tokens", ids.shape[1]):
                raise ValueError("Context mismatch")
            reference = cached.target_cached(target, ids, args.budget, eos).token_ids
            for k in (0, 1, 4, 8):
                def decode():
                    if k:
                        return cached.speculative_cached(target, draft, ids, args.budget, k, eos)
                    return cached.target_cached(target, ids, args.budget, eos)

                if k and decode().token_ids != reference:
                    raise ValueError("Warmup mismatch")
                row = trace(decode, ids.device, args.updates)
                if row["token_ids"] != reference:
                    raise ValueError("Profile mismatch")
                row.update(sample_id=example["sample_id"], k=k, updates=args.updates,
                           workload=example["workload"], budget=args.budget)
                print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
