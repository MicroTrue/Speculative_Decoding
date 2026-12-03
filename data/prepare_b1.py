"""Generate or verify frozen B1 datasets without loading model weights."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from uuid import uuid4

from analysis.retrieval_controls import UnmatchedControlError, replacement_controls
from data.dataset_manifest import example, sha256, supervision, verify_dataset, write_dataset
from data.generate_retrieval import PILOT_CELLS, SPLIT_SEEDS, TOKEN_TOLERANCE, generate_family
from data.natural_workloads import pg19_rows, ultrachat_rows
from models.prepare_models import MODEL_CONFIG, ROOT, prepare_models, snapshot_path


CONFIG = ROOT / "configs/dataset-b1.json"


def retrieval_cells(settings, design):
    if design == "legacy":
        return PILOT_CELLS
    return [(length, distance) for length in settings["context_lengths"]
            for distance in settings["dependency_distances"] if distance + TOKEN_TOLERANCE < length]


def retrieval_rows(tokenizer, settings, families, cells, excluded=None):
    seed_start = settings["seed_start"]
    reserved = set().union(*SPLIT_SEEDS.values(), range(2000, 3000))
    if reserved.intersection(range(seed_start, seed_start + families)):
        raise ValueError("New training seeds overlap reserved validation or test families")
    if not cells or len(set(cells)) != len(cells):
        raise ValueError("Expected distinct feasible retrieval cells")
    accepted = 0
    attempts = settings.get("control_attempts", 128)
    for seed in range(seed_start, seed_start + families + max(100, families)):
        if seed in reserved:
            continue
        try:
            rows = list(retrieval_family(tokenizer, seed, cells, attempts))
        except UnmatchedControlError as error:
            if excluded is not None:
                excluded.append({"seed": seed, "reason": str(error)})
            continue
        yield from rows
        accepted += 1
        if accepted == families:
            return
    raise ValueError("Could not reach the requested count of complete, matched retrieval families")


def retrieval_family(tokenizer, seed, cells, attempts):
    suffix = None
    for row in generate_family(tokenizer, "train", seed, cells):
        try:
            edits = replacement_controls(tokenizer, row, attempts=attempts)
        except UnmatchedControlError as error:
            raise UnmatchedControlError(f"{row['sample_id']}: {error}") from error
        ids = edits.pop("original_input_ids")
        recent = ids[-128:]
        if suffix is not None and suffix != recent:
            raise ValueError(f"Recent suffix changed within {row['pair_id']}")
        suffix = recent
        key, answer = row["evidence_text"].split(": ")
        records = re.findall(r"^(R[0-9A-F]{6}): ([0-9A-F]{6})$", row["prompt"], re.M)
        if (records.count((key, answer)) != 1 or sum(v == answer for _, v in records) != 1
                or f"What value is associated with {key}? Respond with just the value." not in row["prompt"]
                or row["reference_answer"] != answer or len(ids) != row["context_tokens"]
                or len(ids) - row["evidence_position"] != row["dependency_distance"]):
            raise ValueError(f"Invalid evidence or answer in {row['sample_id']}")
        answer_ids = supervision(tokenizer, row["prompt"], answer, ids)
        controls = {name: {key: value for key, value in edit.items() if key != "input_ids"}
                    for name, edit in edits.items()}
        yield {
            **example("retrieval", "train", row["pair_id"], row["sample_id"], "retrieval",
                      row["prompt"], answer, len(ids), answer_ids, seed, "chat_formatted"),
            **row, "replacement_controls": controls,
        }


def parquet_files(settings, cache, offline):
    path = cache / settings["source"].replace("/", "--") / settings["revision"]
    if not offline:
        from huggingface_hub import HfApi, snapshot_download

        upstream = HfApi().list_repo_files(settings["source"], repo_type="dataset", revision=settings["revision"])
        selected = select_parquet(upstream, settings)
        snapshot_download(
            repo_id=settings["source"], repo_type="dataset", revision=settings["revision"],
            local_dir=path, cache_dir=cache / ".hub",
            allow_patterns=[file.as_posix() for files in selected.values() for file in files],
        )
    else:
        selected = select_parquet((file.relative_to(path) for file in path.rglob("*.parquet")), settings)
    return {split: [path / file for file in files] for split, files in selected.items()}


def select_parquet(paths, settings):
    files = defaultdict(list)
    for file in sorted(map(Path, paths)):
        if file.suffix != ".parquet":
            continue
        for split in settings["source_splits"]:
            if file.name.startswith(f"{split}-") or file.parent.name == split:
                files[split].append(file)
    for split in settings["source_splits"]:
        if not files[split]:
            raise FileNotFoundError(f"No pinned {split} Parquet files; acquire the source first")
        if split.startswith("train"):
            if len(files[split]) < settings["train_shards"]:
                raise FileNotFoundError(f"Too few cached {split} Parquet shards for the configuration")
            files[split] = files[split][:settings["train_shards"]]
    return dict(files)


def pg19_source(settings, cache, offline):
    root = cache / settings["source"].replace("/", "--") / settings["revision"]
    list_root = f"https://huggingface.co/datasets/{settings['source']}/resolve/{settings['revision']}/data/"
    source = {"type": "official_pg19_books", "id": settings["source"],
              "revision": settings["revision"], "license": settings["license"],
              "asset_root": settings["asset_root"], "split_lists": {}, "books_read": {}}
    by_split = {}
    membership = set()
    for split in settings["source_splits"]:
        name = f"{split}_files.txt"
        path = cached_file(root / name, list_root + name, offline)
        entries = sorted(path.read_text(encoding="utf-8").split())
        if not entries or any(not re.fullmatch(fr"{split}/[0-9]+\.txt", entry) for entry in entries):
            raise ValueError(f"Unexpected paths in PG-19 official split list: {name}")
        ids = [int(Path(entry).stem) for entry in entries]
        if len(ids) != len(set(ids)) or membership.intersection(ids):
            raise ValueError("A book appears more than once in the official PG-19 lists")
        membership.update(ids)
        random.Random(f"{settings['seed']}:{split}").shuffle(entries)
        by_split[split] = entries
        source["split_lists"][split] = {"file": name, "sha256": sha256(path), "books": len(entries)}
        source["books_read"][split] = {}

    def read(split):
        def book(entry):
            path = cached_file(root / entry, settings["asset_root"] + entry, offline)
            return path.read_bytes()

        entries = by_split[split]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(entries), 16):
                batch = entries[start:start + 16]
                for entry, raw in zip(batch, pool.map(book, batch)):
                    source["books_read"][split][entry] = hashlib.sha256(raw).hexdigest()
                    yield {"book_id": int(Path(entry).stem), "text": raw.decode("utf-8")}

    return read, source


def cached_file(path, url, offline):
    if path.is_file():
        return path
    if offline:
        raise FileNotFoundError(f"Missing pinned source file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}-{uuid4().hex}")
    try:
        for attempt in range(4):
            try:
                with urlopen(url, timeout=30) as stream:
                    staged.write_bytes(stream.read())
                staged.replace(path)
                break
            except (URLError, IncompleteRead, TimeoutError, ConnectionError) as error:
                permanent = isinstance(error, HTTPError) and error.code < 500 and error.code != 429
                if permanent or attempt == 3:
                    raise OSError(f"Could not acquire {url}: {error}") from error
                time.sleep(0.5 * 2 ** attempt)
    finally:
        staged.unlink(missing_ok=True)
    return path


def source_rows(files, fixture):
    if fixture:
        def read(split):
            for path in files[split]:
                with path.open(encoding="utf-8") as stream:
                    yield from (json.loads(line) for line in stream if line.strip())
    else:
        import pyarrow.parquet as pq

        def read(split):
            for path in files[split]:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
                    yield from batch.to_pylist()
    return read


def tokenizer_metadata(tokenizer, models):
    return {**models["target"], "chat_template_sha256": hashlib.sha256(
        tokenizer.chat_template.encode(),
    ).hexdigest(), "transformers": version("transformers"), "tokenizers": version("tokenizers")}


def prepare(args, tokenizer, models):
    profile = json.loads(args.config.read_text(encoding="utf-8"))
    limit = profile["max_sequence_tokens"]
    position_limits = [json.loads((snapshot_path(models[role]) / "config.json").read_text())[
        "max_position_embeddings"
    ] for role in ("draft", "target")]
    if not 0 < limit <= min(position_limits):
        raise ValueError("B1 sequence limit exceeds the configured pair's shared positional capacity")
    settings = profile[args.dataset]
    size = settings["profiles"][args.profile]
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a fresh dataset directory: {args.output_dir}")

    if args.dataset == "retrieval":
        families = size if args.families is None else args.families
        if families < 1:
            raise ValueError("Retrieval requires at least one family")
        cells = retrieval_cells(settings, args.design)
        excluded = []
        rows = retrieval_rows(tokenizer, settings, families, cells, excluded)
        selection = {"design": args.design, "training_families": families, "cells": cells,
                     "token_tolerance": TOKEN_TOLERANCE, "excluded_validation_seeds": [2000, 2999],
                     "excluded_test_seeds": list(SPLIT_SEEDS["test"]),
                     "unmatched_control_families": excluded}
        source = {"type": "synthetic", "generator": "data/generate_retrieval.py"}
    else:
        counts = {**size, **{split: count for split, count in (
            ("train", args.train), ("validation", args.validation), ("test", args.test),
        ) if count is not None}}
        if any(count < 1 for count in counts.values()):
            raise ValueError("Natural workloads require positive counts in every split")
        fixture = args.fixture_dir is not None
        if fixture:
            files = {split: [args.fixture_dir / f"{split}.jsonl"] for split in settings["source_splits"]}
        elif args.dataset == "pg19":
            files = None
        else:
            files = parquet_files(settings, args.cache_dir, args.offline)
        if files is None:
            read, source = pg19_source(settings, args.cache_dir, args.offline)
        else:
            read = source_rows(files, fixture)
            source = {
                "type": "fixture" if fixture else "pinned_hugging_face_parquet",
                "id": None if fixture else settings["source"],
                "revision": None if fixture else settings["revision"],
                "license": None if fixture else settings["license"],
                "shards": {split: [{"file": file.name, "sha256": sha256(file)} for file in paths]
                           for split, paths in files.items()},
            }
        selection = {"counts": counts}
        builder = pg19_rows if args.dataset == "pg19" else ultrachat_rows
        rows = builder(tokenizer, read, settings, counts, limit)
    code_paths = ("data/prepare_b1.py", "data/dataset_manifest.py", "data/generate_retrieval.py",
                  "data/natural_workloads.py", "analysis/retrieval_controls.py", "models/prepare_models.py")
    return write_dataset(args.output_dir, rows, {
        "dataset_name": args.dataset, "dataset_version": "b1-v1", "profile": args.profile,
        "max_sequence_tokens": limit, "source": source, "tokenizer": tokenizer_metadata(tokenizer, models),
        "settings": settings, "selection": selection, "config_sha256": sha256(args.config),
        "code_sha256": {path: sha256(ROOT / path) for path in code_paths},
        "model_pair_config_sha256": sha256(MODEL_CONFIG),
    }, tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("retrieval", "pg19", "ultrachat", "verify"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--profile", choices=("smoke", "pilot", "main"), default="smoke")
    parser.add_argument("--design", choices=("grid", "legacy"), default="grid")
    parser.add_argument("--families", type=int)
    parser.add_argument("--train", type=int)
    parser.add_argument("--validation", type=int)
    parser.add_argument("--test", type=int)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/b1")
    parser.add_argument("--fixture-dir", type=Path, help="Local JSONL fixtures, explicitly marked in the manifest")
    parser.add_argument("--offline", action="store_true", help="Read sources from the pinned local cache")
    args = parser.parse_args()
    tokenizer, models = prepare_models(offline=True)
    if args.dataset == "verify":
        manifest = verify_dataset(args.output_dir, tokenizer)
        if manifest["tokenizer"] != tokenizer_metadata(tokenizer, models):
            raise ValueError("The current tokenizer or its package versions differ from the frozen manifest")
    else:
        manifest = prepare(args, tokenizer, models)
    counts = {split: stats["examples"] for split, stats in manifest["splits"].items()}
    print(f"{manifest['dataset_name']} {manifest['profile']}: {counts}, {manifest['artifact']['sha256']}")


if __name__ == "__main__":
    main()
