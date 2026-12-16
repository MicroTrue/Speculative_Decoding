"""Write and verify the shared B1 JSONL contract and frozen manifests."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(path, split):
    """Decode only the requested rows of an already fingerprinted B1 or v3 payload."""
    field = re.compile(rb'(?<!\\)"split"\s*:\s*"(train|validation|test)"')
    with Path(path).open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            match = field.search(line)
            if match is None:
                raise ValueError("Dataset row has no recognized split")
            if match[1].decode("ascii") == split:
                row = json.loads(line)
                if row["split"] != split:
                    raise ValueError("Decoded dataset split differs from the source record")
                yield row


def supervision(tokenizer, prompt, response, context_ids=None):
    if context_ids is None:
        context_ids = tokenizer.encode(prompt, add_special_tokens=False)
    joined = tokenizer.encode(prompt + response, add_special_tokens=False)
    if len(joined) <= len(context_ids) or joined[:len(context_ids)] != context_ids:
        raise ValueError("Reference response changes the tokenized prompt boundary")
    return joined[len(context_ids):]


def example(dataset, split, group, sample, task, prompt, reference, context, response,
            seed, prompt_format, **extra):
    return {
        "dataset_name": dataset, "dataset_version": "b1-v1",
        "sample_id": sample, "group_id": group, "pair_id": group, "source_id": group,
        "split": split, "task_type": task, "workload": dataset,
        "prompt": prompt, "prompt_format": prompt_format, "reference_response": reference,
        "context_tokens": context, "response_tokens": len(response), "response_token_ids": response,
        "supervision_start": context, "supervision_end": context + len(response),
        "dependency_distance": None, "evidence_position": None, "seed": seed, **extra,
    }


class DatasetAudit:
    def __init__(self, dataset, limit, tokenizer=None):
        self.dataset, self.limit, self.tokenizer = dataset, limit, tokenizer
        self.samples = set()
        self.groups = {}
        self.content = {}
        self.stats = defaultdict(lambda: {
            "examples": 0, "groups": set(), "context_tokens": Counter(),
            "response_tokens": Counter(), "cells": Counter(), "jsonl_bytes": 0,
        })

    def add(self, row, byte_count):
        sample, split, group = (row[key] for key in ("sample_id", "split", "group_id"))
        if sample in self.samples or split not in {"train", "validation", "test"}:
            raise ValueError(f"Duplicate sample or invalid split: {sample}")
        self.samples.add(sample)
        if self.groups.setdefault(group, split) != split:
            raise ValueError(f"Group appears across splits: {group}")
        if row["dataset_name"] != self.dataset or row["dataset_version"] != "b1-v1":
            raise ValueError(f"Unexpected dataset identity: {sample}")
        prompt, reference = row["prompt"], row["reference_response"]
        fingerprint = hashlib.sha256((prompt + "\0" + reference).encode()).hexdigest()
        if fingerprint in self.content:
            raise ValueError(f"Duplicate prompt/reference content: {sample}")
        self.content[fingerprint] = sample
        context, response = row["context_tokens"], row["response_tokens"]
        if (not prompt or not reference or not 0 < context < context + response <= self.limit
                or len(row["response_token_ids"]) != response
                or (row["supervision_start"], row["supervision_end"]) != (context, context + response)
                or row["prompt_format"] not in {"raw_text", "chat_formatted"}):
            raise ValueError(f"Invalid prompt or supervision fields: {sample}")
        if self.tokenizer:
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) != context or supervision(self.tokenizer, prompt, reference, ids) != row["response_token_ids"]:
                raise ValueError(f"Tokenizer mismatch: {sample}")
        stats = self.stats[split]
        stats["examples"] += 1
        stats["groups"].add(group)
        stats["context_tokens"][context] += 1
        stats["response_tokens"][response] += 1
        stats["jsonl_bytes"] += byte_count
        if row["dependency_distance"] is not None:
            stats["cells"][f"{row['target_context_tokens']}/{row['target_dependency_distance']}"] += 1

    def summary(self):
        result = {}
        for split, stats in sorted(self.stats.items()):
            summaries = {}
            for field in ("context_tokens", "response_tokens"):
                histogram = stats[field]
                count = sum(length * n for length, n in histogram.items())
                summaries[field] = {"total": count, "mean": count / stats["examples"],
                                    "distribution": {str(k): histogram[k] for k in sorted(histogram)}}
            result[split] = {
                "examples": stats["examples"], "independent_groups": len(stats["groups"]),
                "group_ids": sorted(stats["groups"]), **summaries,
                "processed_tokens": summaries["context_tokens"]["total"] + summaries["response_tokens"]["total"],
                "supervised_tokens": summaries["response_tokens"]["total"],
                "cells": dict(sorted(stats["cells"].items())), "jsonl_bytes": stats["jsonl_bytes"],
            }
        return result


def write_dataset(directory, rows, metadata, tokenizer):
    if directory.exists():
        raise FileExistsError(f"Choose a fresh dataset directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    audit = DatasetAudit(metadata["dataset_name"], metadata["max_sequence_tokens"], tokenizer)
    staging = directory.with_name(f".{directory.name}-{uuid4().hex}")
    staging.mkdir()
    path = staging / "examples.jsonl"
    manifest_path = staging / "manifest.json"
    try:
        with path.open("wb") as stream:
            for row in rows:
                data = (json.dumps(row) + "\n").encode("ascii")
                audit.add(row, len(data))
                stream.write(data)
        stats = audit.summary()
        if not stats:
            raise ValueError("Refusing to freeze an empty dataset")
        manifest = {
            **metadata, "splits": stats,
            "artifact": {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)},
            "validation": {"schema": "passed", "split_isolation": "passed",
                           "duplicates": "none", "tokenization_and_supervision": "passed"},
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        if directory.exists():
            raise FileExistsError(f"Choose a fresh dataset directory: {directory}")
        staging.rename(directory)
    finally:
        if staging.exists():
            path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
            staging.rmdir()
    return manifest


def verify_dataset(directory, tokenizer):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / manifest["artifact"]["path"]
    if sha256(path) != manifest["artifact"]["sha256"] or path.stat().st_size != manifest["artifact"]["bytes"]:
        raise ValueError(f"Dataset hash or size mismatch: {path}")
    audit = DatasetAudit(manifest["dataset_name"], manifest["max_sequence_tokens"], tokenizer)
    with path.open("rb") as stream:
        for line in stream:
            audit.add(json.loads(line), len(line))
    if audit.summary() != manifest["splits"]:
        raise ValueError("Recomputed dataset statistics differ from the manifest")
    return manifest
