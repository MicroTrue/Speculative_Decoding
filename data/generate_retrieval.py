"""Generate paired retrieval prompts with measured token distances and disjoint splits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from models.prepare_models import ROOT, prepare_models


SPLIT_SEEDS = {
    "train": range(1000, 1004),
    "validation": range(2000, 2004),
    "test": range(3000, 3010),
}
PILOT_CELLS = [
    (1024, 128), (2048, 128), (4096, 128), (8192, 128),
    (8192, 512), (8192, 2048), (8192, 4096), (8192, 7168),
]
TOKEN_TOLERANCE = 24
FIXED_SUFFIX_RECORDS = 6
FIXED_SUFFIX_PADDING_PHRASE = "Recent context is fixed. "
MIN_RECENT_SUFFIX_TOKENS = 128


def nearest_index(measure, stop, goal):
    """Find the closest index in a nondecreasing integer measurement."""
    low, high = 0, stop
    while low < high:
        middle = (low + high) // 2
        if measure(middle) < goal:
            low = middle + 1
        else:
            high = middle
    return min({max(0, low - 1), low}, key=lambda i: (abs(measure(i) - goal), i))


def generate_family(tokenizer, split, seed, cells):
    rng = random.Random(seed)
    limit = max(length for length, _ in cells)
    keys = rng.sample(range(16 ** 6), limit + FIXED_SUFFIX_RECORDS + 1)
    values = rng.sample(range(16 ** 6), limit + FIXED_SUFFIX_RECORDS + 1)
    target_key = f"R{keys[0]:06X}"
    answer = f"{values[0]:06X}"
    evidence = f"{target_key}: {answer}"
    distractors = [f"R{key:06X}: {value:06X}\n" for key, value in zip(keys[1:], values[1:])]
    body = distractors[:-FIXED_SUFFIX_RECORDS]
    fixed_suffix = distractors[-FIXED_SUFFIX_RECORDS:]
    evidence_token_length = len(tokenizer.encode(evidence + "\n", add_special_tokens=False))
    control_replacement = min(
        distractors,
        key=lambda record: (abs(len(tokenizer.encode(record, add_special_tokens=False)) - evidence_token_length), record),
    )
    control_token_length = len(tokenizer.encode(control_replacement, add_special_tokens=False))

    placeholder = "RECORD_LIST_PLACEHOLDER"
    user_message = (
        "Read the records below. Each record maps a key to a value.\n\n"
        f"{placeholder}\nWhat value is associated with {target_key}? Respond with just the value."
    )
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}], tokenize=False, add_generation_prompt=True,
    )
    prefix, suffix = template.split(placeholder)
    fixed_suffix_padding_repetitions = next(
        repetitions for repetitions in range(8)
        if len(tokenizer.encode(
            "".join(fixed_suffix)
            + FIXED_SUFFIX_PADDING_PHRASE * repetitions
            + "\n" + suffix,
            add_special_tokens=False,
        )) >= MIN_RECENT_SUFFIX_TOKENS
    )
    fixed_suffix_padding = FIXED_SUFFIX_PADDING_PHRASE * fixed_suffix_padding_repetitions + "\n"

    def render(body_count, after_body_count):
        if not 0 <= after_body_count <= body_count <= len(body):
            raise ValueError("Invalid body/suffix record counts")
        before_count = body_count - after_body_count
        before = "".join(body[:before_count])
        after = "".join(body[before_count:body_count] + fixed_suffix) + fixed_suffix_padding
        return prefix + before + evidence + "\n" + after + suffix, len(prefix) + len(before)

    def context_size(body_count):
        prompt, _ = render(body_count, 0)
        return len(tokenizer.encode(prompt, add_special_tokens=False))

    distractor_counts = {}
    pair_id = f"retrieval-{seed}"
    for length, distance in cells:
        if length not in distractor_counts:
            distractor_counts[length] = nearest_index(context_size, len(body), length)
        body_count = distractor_counts[length]

        def measure(after_body_count):
            prompt, evidence_start = render(body_count, after_body_count)
            offsets = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            evidence_end = evidence_start + len(evidence)
            first = next(i for i, (_, end) in enumerate(offsets) if end > evidence_start)
            end = next((i for i in range(first, len(offsets)) if offsets[i][0] >= evidence_end), len(offsets))
            return prompt, len(offsets), first, end

        def distance_from_end(after_body_count):
            _, context_tokens, first, _ = measure(after_body_count)
            return context_tokens - first

        after_body_count = nearest_index(distance_from_end, body_count, distance)
        prompt, context_tokens, evidence_start, evidence_end = measure(after_body_count)
        actual_distance = context_tokens - evidence_start
        if abs(context_tokens - length) > TOKEN_TOLERANCE or abs(actual_distance - distance) > TOKEN_TOLERANCE:
            raise ValueError(f"{pair_id}: wanted ({length}, {distance}), got ({context_tokens}, {actual_distance})")

        yield {
            "sample_id": f"{pair_id}-l{length}-d{distance}",
            "pair_id": pair_id,
            "split": split,
            "prompt": prompt,
            "reference_answer": answer,
            "answer_format": "six_hex_characters",
            "evidence_text": evidence,
            "control_replacement": control_replacement.rstrip("\n"),
            "control_token_length_delta": control_token_length - evidence_token_length,
            "fixed_suffix_padding_repetitions": fixed_suffix_padding_repetitions,
            "context_tokens": context_tokens,
            "evidence_position": evidence_start,
            "evidence_end_position": evidence_end,
            "dependency_distance": actual_distance,
            "target_context_tokens": length,
            "target_dependency_distance": distance,
            "seed": seed,
            "task_type": "retrieval",
        }


def write_pilot(tokenizer, settings, output_dir, validation_families=4):
    if not 1 <= validation_families <= 1000:
        raise ValueError("validation_families must be between 1 and 1000")
    split_seeds = {**SPLIT_SEEDS, "validation": range(2000, 2000 + validation_families)}
    records = [row for split, seeds in split_seeds.items() for seed in seeds
               for row in generate_family(tokenizer, split, seed, PILOT_CELLS)]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "paired-retrieval.jsonl").write_bytes(data)
    manifest = {
        "dataset": "synthetic-key-value-retrieval-pilot-v3",
        "tokenizer": settings["target"],
        "split_seeds": {split: list(seeds) for split, seeds in split_seeds.items()},
        "counts": dict(Counter(row["split"] for row in records)),
        "cells": PILOT_CELLS,
        "token_tolerance": TOKEN_TOLERANCE,
        "fixed_suffix_records": FIXED_SUFFIX_RECORDS,
        "fixed_suffix_padding_phrase": FIXED_SUFFIX_PADDING_PHRASE,
        "min_recent_suffix_tokens": MIN_RECENT_SUFFIX_TOKENS,
        "answer_format": "six_hex_characters",
        "jsonl_sha256": hashlib.sha256(data).hexdigest(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/generated/paired-retrieval")
    parser.add_argument("--offline", action="store_true", help="Use the local workspace cache only")
    parser.add_argument("--validation-families", type=int, default=4,
                        help="Validation seed count starting at 2000; train/test seeds stay fixed")
    args = parser.parse_args()
    tokenizer, settings = prepare_models(offline=args.offline)
    manifest = write_pilot(tokenizer, settings, args.output_dir, args.validation_families)
    print(f"Wrote {manifest['counts']} to {args.output_dir}")


if __name__ == "__main__":
    main()
