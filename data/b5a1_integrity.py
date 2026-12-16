"""Deterministic selection and cross-split checks for the B5-A1 freeze."""

from collections import Counter, defaultdict
import hashlib
import json
import re


WORKLOADS = ("retrieval", "pg19", "ultrachat")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def category(row):
    key = row.get("context_bucket", row.get("target_context_tokens", row["context_tokens"]))
    return "-".join(map(str, key)) if isinstance(key, list) else str(key)


def rank(row, seed):
    return digest(f"{seed}:{row['group_id']}:{row['sample_id']}")


def balanced(rows, seed, *, positions=None, groups=None):
    """Select at most one example per source, balancing context categories."""
    if (positions is None) == (groups is None):
        raise ValueError("Provide exactly one selection budget")
    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda r: rank(r, seed)):
        buckets[category(row)].append(row)
    chosen, seen, exposure = [], set(), Counter()
    total = 0
    while buckets and (total < positions if positions is not None else len(seen) < groups):
        key = min(buckets, key=lambda k: (exposure[k], int(k.split("-")[0])))
        available = buckets[key]
        row = next((r for r in available if r["group_id"] not in seen), None)
        if row is None:
            del buckets[key]
            continue
        if positions is not None and total + row["response_tokens"] > positions:
            nearby = [r for r in available if r["group_id"] not in seen]
            row = min(nearby, key=lambda r: abs(positions - total - r["response_tokens"]))
            if chosen and abs(positions - total - row["response_tokens"]) >= positions - total:
                del buckets[key]
                continue
        chosen.append(row)
        seen.add(row["group_id"])
        total += row["response_tokens"]
        exposure[key] += row["response_tokens"] if positions is not None else 1
    return chosen


def family_cohort(rows, seed, target):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)
    ordered = sorted(grouped, key=lambda group: (digest(f"{seed}:{group}"), group))
    chosen, total = [], 0
    for group in ordered:
        family = grouped[group]
        cost = sum(r["response_tokens"] for r in family)
        if chosen and abs(target - total) < abs(target - total - cost):
            break
        chosen.extend(family)
        total += cost
    return chosen


def stats(rows):
    context, response, input_counts = Counter(), Counter(), Counter()
    strata, distances, cells = defaultdict(Counter), Counter(), Counter()
    groups = set()
    for row in rows:
        c, r = row["context_tokens"], row["response_tokens"]
        bucket = strata[category(row)]
        bucket.update(examples=1, supervised_positions=r, processed_input_tokens=c + r)
        groups.add(row["group_id"])
        context[c] += 1
        response[r] += 1
        input_counts[c + r] += 1
        if row.get("target_dependency_distance") is not None:
            distances[row["dependency_distance"]] += 1
            cells[f"{category(row)}/{row['target_dependency_distance']}"] += 1
    return {"examples": len(rows), "independent_groups": len(groups), "supervised_positions": sum(k * v for k, v in response.items()),
            "processed_input_tokens": sum(k * v for k, v in input_counts.items()), "context_lengths": dict(context),
            "response_lengths": dict(response), "context_categories": {k: dict(v) for k, v in strata.items()},
            "dependency_distances": dict(distances), "retrieval_cells": dict(cells)}


def row_hashes(row):
    prompt, reference = row["prompt"], row["reference_response"]
    return digest(prompt), digest(prompt + "\0" + reference)


def audit_split(name, parts, historical_train, historical_validation, reserved):
    rows = [r for split, items in parts.items() for r in items if r["split"] == split and r["dataset_name"] == name]
    if len(rows) != sum(map(len, parts.values())):
        raise ValueError(f"Unexpected dataset/split in {name}")
    train, val = ({r["group_id"] for r in parts[key]} for key in ("train", "validation"))
    if train & (val | historical_validation | reserved) or val & (historical_train | reserved):
        raise ValueError(f"Source groups cross historical or frozen splits: {name}")
    for key, values in (("sample_id", [r["sample_id"] for r in rows]),
                        ("prompt", [row_hashes(r)[0] for r in rows]),
                        ("prompt and reference", [row_hashes(r)[1] for r in rows])):
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {key} in {name}")
    if name == "retrieval" and any(r["group_id"] != f"retrieval-{r['seed']}" for r in rows):
        raise ValueError("Retrieval family and seed differ")
    if name == "ultrachat":
        if len({r["source_id"] for r in rows}) != len(rows):
            raise ValueError("An UltraChat source prompt ID was repeated")
        for r in rows:
            train_row = r["split"] == "train"
            if r["source_split"] != ("train_sft" if train_row else "test_sft") or (
                    not train_row and int(digest(f"42:{r['group_id']}"), 16) % 2):
                raise ValueError("An UltraChat conversation differs from the original split rule")
    if name == "pg19":
        spans = defaultdict(list)
        for r in rows:
            start, boundary, end = (r[k] for k in ("book_token_start", "book_token_boundary", "book_token_end"))
            if (r["source_split"] != r["split"] or not 0 <= start < boundary < end
                    or boundary - start != r["context_tokens"] or end - boundary != r["response_tokens"]):
                raise ValueError("PG-19 continuation is not contiguous with the source context")
            spans[r["group_id"]].append((start, end))
        for group, windows in spans.items():
            ordered = sorted(windows)
            if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
                raise ValueError(f"Overlapping excerpts in PG-19 book {group}")


def pg19_overlap(train, validation, words=64):
    """Find normalized contiguous word spans shared across different books/splits."""
    def shingles(row):
        tokens = re.findall(r"\w+", (row["prompt"] + row["reference_response"]).casefold())
        for i in range(len(tokens) - words + 1):
            yield hashlib.blake2b(" ".join(tokens[i:i + words]).encode(), digest_size=16).digest()

    held = {key: row["sample_id"] for row in validation for key in shingles(row)}
    matches = set()
    for row in train:
        for key in shingles(row):
            if key in held:
                matches.add((row["sample_id"], held[key]))
    return sorted(matches)
