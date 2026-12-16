"""Freeze B5-A1 datasets using pinned tokenizers and existing B1/B4 contracts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis.measure_sensitivity import load_rows
from analysis.retrieval_controls import UnmatchedControlError
from data.b5a1_integrity import WORKLOADS, audit_split, balanced, family_cohort, json_file, pg19_overlap, row_hashes, stats, write_json
from data.dataset_manifest import DatasetAudit, example, read_split, sha256, verify_dataset, write_dataset
from data.generate_retrieval import TOKEN_TOLERANCE
from data.natural_workloads import book_windows, stable_hash
from data.prepare_b1 import tokenizer_metadata, retrieval_cells, retrieval_family
from distillation.prepare_b4_validation import write_generation
from evaluation.benchmark import read_examples
from models.prepare_models import MODEL_CONFIG, ROOT, prepare_models


B1 = ROOT / "configs/dataset-b1.json"
POLICY = ROOT / "configs/b5/datasets.json"
B4_TRAIN = ROOT / "configs/b4/full-pilot/cohort.json"
B4_VALIDATION = ROOT / "data/processed/b4a-validation-final/validation.json"


def pilot_paths(name, profile):
    parent = "generated" if name == "retrieval" else "processed"
    return ROOT / "data" / parent / f"b1-{name}-{profile}"


def source_pool(directory, name, pair, expected=None):
    path = directory / "manifest.json"
    manifest = json_file(path)
    model = pair["target"]
    if (expected and sha256(path) != expected or manifest["dataset_name"] != name
            or manifest["model_pair_config_sha256"] != sha256(MODEL_CONFIG)
            or any(manifest["tokenizer"][key] != model[key] for key in ("id", "revision"))):
        raise ValueError(f"Unexpected pinned B1 source: {path}")
    artifact = manifest["artifact"]
    if artifact["path"] != "examples.jsonl":
        raise ValueError("Unexpected B1 payload path")
    payload = directory / artifact["path"]
    if sha256(payload) != artifact["sha256"] or payload.stat().st_size != artifact["bytes"]:
        raise ValueError(f"B1 payload fingerprint differs: {name}")
    result = {}
    for split in ("train", "validation"):
        if split not in manifest["splits"]:
            result[split] = []
            continue
        original = manifest["splits"][split]
        rows = list(read_split(payload, split))
        check = stats(rows)
        if (original["examples"] != check["examples"] or original["processed_tokens"] != check["processed_input_tokens"]
                or original["supervised_tokens"] != check["supervised_positions"]
                or set(original["group_ids"]) != {r["group_id"] for r in rows}
                or len({r["sample_id"] for r in rows}) != len(rows)
                or len({row_hashes(r) for r in rows}) != len(rows)):
            raise ValueError(f"B1 split does not match its manifest: {name}/{split}")
        result[split] = rows
    reserved = set(manifest["splits"].get("test", {}).get("group_ids", ()))
    return manifest, result, reserved


def official_pg19(root, manifest):
    memberships = {}
    for split, metadata in manifest["source"]["split_lists"].items():
        path = root / metadata["file"]
        entries = path.read_text(encoding="utf-8").split()
        if sha256(path) != metadata["sha256"] or len(entries) != metadata["books"] or len(entries) != len(set(entries)):
            raise ValueError(f"Official PG-19 split metadata differs: {split}")
        memberships[split] = {Path(entry).stem for entry in entries}
    if any(len(memberships[k]) != manifest["source"]["split_lists"][k]["books"] for k in memberships
           ) or len(set.union(*memberships.values())) != sum(map(len, memberships.values())):
        raise ValueError("Official PG-19 book IDs appear across splits")
    return memberships


def pg19_validation(tokenizer, b1, policy, existing, required, source_root, official, limit):
    settings = b1["pg19"]
    chosen = existing if len({r["group_id"] for r in existing}) <= required else balanced(
        existing, policy["seed"], groups=required)
    used = {r["group_id"] for r in chosen}
    added = {}
    for book, fingerprint in policy["supplemental_pg19_validation"].items():
        if len(used) >= required:
            break
        if book in used or book not in official["validation"]:
            raise ValueError(f"Supplemental book is outside the unused official validation pool: {book}")
        path = source_root / "validation" / f"{book}.txt"
        if not path.is_file():
            continue
        if sha256(path) != fingerprint:
            raise ValueError(f"Supplemental validation book hash differs: {book}")
        tokens = tokenizer.encode(path.read_bytes().decode("utf-8"), add_special_tokens=False)
        contexts, responses = settings["context_lengths"], settings["response_lengths"]
        offset = len(added) % len(responses)
        cells = [(length, responses[(i + offset) % len(responses)]) for i, length in enumerate(contexts)]
        remaining = Counter(cell for cell in cells if sum(cell) <= limit)
        count = 0
        for start, prompt, reference, context, response in book_windows(tokenizer, tokens, cells, remaining, len(cells)):
            chosen.append(example("pg19", "validation", book, f"pg19-{stable_hash(book)[:20]}-{start}-{context}-{len(response)}",
                                  "continuation", prompt, reference, context, response, settings["seed"], "raw_text",
                                  source_split="validation", book_token_start=start, book_token_boundary=start + context,
                                  book_token_end=start + context + len(response), generation_budget=settings["generation_budget"]))
            remaining[context, len(response)] -= 1
            count += 1
        if count:
            used.add(book)
            added[book] = {"sha256": fingerprint, "examples": count}
    return chosen, added


def build_family(seed, cells, attempts):
    # Workers open tokenizers only. No model tensors enter dataset preparation.
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER, _ = prepare_models(offline=True)
        _TOKENIZER.model_max_length = 1000000000
    try:
        rows = list(retrieval_family(_TOKENIZER, seed, cells, attempts))
    except UnmatchedControlError:
        return seed, None
    for row in rows:
        row["split"] = "validation"
    return seed, rows


_TOKENIZER = None


def retrieval_validation(pool, policy, b1, args, b4):
    path = args.historical_retrieval / "manifest.json"
    old = json_file(path)
    payload = args.historical_retrieval / "paired-retrieval.jsonl"
    origin = b4["datasets"]["retrieval"]["source"]
    if (sha256(path) != origin["manifest_sha256"] or sha256(payload) != old["jsonl_sha256"]
            or old["jsonl_sha256"] != origin["payload_sha256"]):
        raise ValueError("Historical validation payload failed its B4 fingerprint")
    historical = {r["sample_id"]: r for r in read_split(payload, "validation")}
    seeds = old["split_seeds"]
    if ({r["seed"] for r in historical.values()} != set(seeds["validation"])
            or len(historical) != old["counts"]["validation"]):
        raise ValueError("Historical retrieval rows differ from split metadata")
    occupied = set().union(seeds["train"], seeds["validation"], seeds["test"], range(1000, 4000),
                           (row["seed"] for row in pool))
    start = policy["new_retrieval_seed_start"]
    target = policy["validation_groups"]["retrieval"]
    new_range = range(start, start + max(100, target * 2))
    if any(seed in occupied for seed in new_range):
        raise ValueError("New retrieval seeds intersect prior assignments")
    build = partial(build_family, cells=old["cells"], attempts=b1["retrieval"]["control_attempts"])
    kept, rejected, reused, added = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        all_seeds = seeds["validation"] + list(new_range)
        for offset in range(0, len(all_seeds), args.workers):
            if len(reused) + len(added) >= target:
                break
            batch = all_seeds[offset:offset + args.workers]
            for seed, rows in pool.map(build, batch):
                if rows is None:
                    rejected.append(seed)
                    continue
                if seed in seeds["validation"]:
                    for r in rows:
                        h = historical[r["sample_id"]]
                        if any(r[k] != h[k] for k in ("prompt", "reference_answer", "context_tokens", "dependency_distance")):
                            raise ValueError("Historical retrieval prompt or causal boundary changed")
                    reused.append(seed)
                else:
                    added.append(seed)
                kept.extend(rows)
                if len(reused) + len(added) == target:
                    break
    return kept, {"historical_seeds": reused, "new_seeds": added, "rejected_seeds": rejected,
                  "historical_manifest_sha256": sha256(path), "historical_payload_sha256": sha256(payload),
                  "legacy_payload_examples": len(historical), "test_seeds": seeds["test"],
                  "prior_validation_seeds": seeds["validation"], "legacy_train_seeds": seeds["train"]}


def initialize(args, policy, tokenizer, pair):
    b1 = json_file(B1)
    b4 = json_file(B4_VALIDATION)
    baselines = json_file(B4_TRAIN)["rows"]
    b4_train = {n: {r["group_id"] for r in baselines if r["dataset"] == n} for n in WORKLOADS}
    train_ids = {r["sample_id"] for r in baselines}
    sources, cohort, audit = {}, {}, {}
    for name in ("pg19", "ultrachat", "retrieval"):
        directory = pilot_paths(name, "pilot")
        manifest, eligible, reserved = source_pool(directory, name, pair, policy["pilot_manifest_sha256"][name])
        smoke_manifest, smoke, smoke_reserved = source_pool(pilot_paths(name, "smoke"), name, pair)
        reserved |= smoke_reserved
        limit = manifest["max_sequence_tokens"]
        for split in ("train", "validation"):
            checked = DatasetAudit(name, limit)
            for row in eligible[split]:
                checked.add(row, 0)
        earlier_val = set(b4["datasets"][name]["source_groups"]) | {r["group_id"] for r in eligible["validation"] + smoke["validation"]}
        if not b4_train[name] <= {r["group_id"] for r in eligible["train"]}:
            raise ValueError(f"B4 training groups missing from the audited B1 source: {name}")
        chosen = (family_cohort(eligible["train"], policy["seed"], policy["training_positions"][name]) if name == "retrieval"
                  else balanced(eligible["train"], policy["seed"], positions=policy["training_positions"][name]))
        if not chosen:
            raise ValueError(f"Training includes no eligible examples: {name}")
        extra = {}
        leakage_excluded = []
        if name == "retrieval":
            cells = {tuple(x) for x in retrieval_cells(b1[name], "grid")}
            groups = defaultdict(set)
            for r in eligible["train"]:
                groups[r["group_id"]].add((r["target_context_tokens"], r["target_dependency_distance"]))
            if any(found != cells for found in groups.values()):
                raise ValueError("B1 training retrieval family is missing a design cell")
            validation, extra = retrieval_validation(eligible["train"], policy, b1, args, b4)
            reserved |= {f"retrieval-{x}" for x in extra["test_seeds"]}
            earlier_val |= {f"retrieval-{x}" for x in extra["prior_validation_seeds"]}
            b4_train[name] |= {f"retrieval-{x}" for x in extra["legacy_train_seeds"]}
        elif name == "pg19":
            official = official_pg19(args.pg19_source, manifest)
            reserved |= official["test"]
            earlier_val |= official["validation"]
            validation, added = pg19_validation(tokenizer, b1, policy, list(eligible["validation"]),
                                               policy["validation_groups"][name], args.pg19_source, official, limit)
            if any(r["group_id"] not in official[key] for key, rows in (("train", eligible["train"]), ("validation", validation)) for r in rows):
                raise ValueError("Selected PG-19 example differs from official membership")
            prior_pg19 = [row for row in eligible["train"] if row["sample_id"] in train_ids]
            matches = pg19_overlap(eligible["train"], validation)
            if {a for a, _ in matches} & {row["sample_id"] for row in prior_pg19}:
                raise ValueError("Expanded PG-19 validation overlaps text seen in B4 training")
            train_groups = {row["sample_id"]: row["group_id"] for row in eligible["train"]}
            excluded_groups = {train_groups[a] for a, _ in matches}
            leakage_excluded = [row for row in eligible["train"] if row["group_id"] in excluded_groups]
            chosen = balanced([r for r in eligible["train"] if r["group_id"] not in excluded_groups], policy["seed"],
                              positions=policy["training_positions"][name])
            if not chosen or pg19_overlap(chosen + prior_pg19, validation):
                raise ValueError("Selected PG-19 training still overlaps validation text after screening")
            extra = {"books_added": added, "official_group_counts": {k: len(v) for k, v in official.items()},
                     "cross_split_overlap_word_threshold": 64, "screened_excerpt_matches": matches,
                     "excluded_training_book_ids": sorted(excluded_groups), "cross_split_matching_excerpts": 0}
        else:
            validation = balanced(eligible["validation"], policy["seed"], groups=policy["validation_groups"][name])
        parts = {"train": chosen, "validation": validation}
        audit_split(name, parts, b4_train[name], earlier_val, reserved)
        if not validation:
            raise ValueError(f"No validation examples are available: {name}")
        old_prompts, old_payloads = set(), set()
        historic_path = B4_VALIDATION.parent / b4["datasets"][name]["manifest"]
        historic_manifest = json_file(historic_path)
        historic_payload = historic_path.parent / historic_manifest["artifact"]["path"]
        if (sha256(historic_path) != b4["datasets"][name]["manifest_sha256"]
                or sha256(historic_payload) != b4["datasets"][name]["payload_sha256"]):
            raise ValueError("Frozen B4 validation changed")
        for row in read_split(historic_payload, "validation"):
            a, b = row_hashes(row)
            old_prompts.add(a)
            old_payloads.add(b)
        if any(a in old_prompts or b in old_payloads for a, b in map(row_hashes, chosen)):
            raise ValueError(f"A previously held-out prompt or reference reappeared in training: {name}")
        revision = manifest["source"].get("revision", manifest["code_sha256"]["data/generate_retrieval.py"])
        sources[name] = {"b1_manifest_sha256": sha256(directory / "manifest.json"), "b1_payload_sha256": manifest["artifact"]["sha256"],
                         "source": manifest["source"].get("id", "synthetic-retrieval"), "revision": revision,
                         "supplement": extra, "smoke_manifest_sha256": sha256(pilot_paths(name, "smoke") / "manifest.json")}
        for split, rows in parts.items():
            for row in rows:
                row["source_revision"] = revision
                row["input_tokens"] = row["context_tokens"] + row["response_tokens"]
                row["prompt_sha256"], row["payload_sha256"] = row_hashes(row)
        cohort[name] = parts
        pilot_ids = {r["sample_id"] for rows in eligible.values() for r in rows}
        pilot_groups = {r["group_id"] for rows in eligible.values() for r in rows}
        audit[name] = {"eligible_b1_pilot": {k: stats(v) for k, v in eligible.items()},
                       "leakage_screen_excluded_b1_train": stats(leakage_excluded),
                       "selected": {k: stats(v) for k, v in parts.items()},
                       "b1_smoke_outside_pilot": {k: {"distinct_samples": sum(r["sample_id"] not in pilot_ids for r in v),
                                                       "distinct_groups": len({r["group_id"] for r in v} - pilot_groups)} for k, v in smoke.items()},
                       "reserved_groups_metadata_only": len(reserved), "smoke_reserved_groups_metadata_only": len(smoke_reserved),
                       "b4_training_groups": len({r["group_id"] for r in baselines if r["dataset"] == name}),
                       "selected_validation_groups_previously_in_b4": sorted({r["group_id"] for r in validation} & set(b4["datasets"][name]["source_groups"])),
                       "b4_validation_prompt_matches_in_train": 0, "selected_exact_duplicates": 0,
                       "selected_source_group_leakage": 0, "selected_train_examples_previously_in_b4": sum(r["sample_id"] in train_ids for r in chosen)}
        print(f"Selected {name} validation rows: {len(validation)}", flush=True)
        print(f"Selected {name} training rows: {len(chosen)}", flush=True)
    all_rows = [r for parts in cohort.values() for rows in parts.values() for r in rows]
    for key in ("sample_id", "prompt_sha256", "payload_sha256"):
        if len({r[key] for r in all_rows}) != len(all_rows):
            raise ValueError(f"Duplicate {key} across frozen workloads")
    return b1, cohort, sources, audit


def freeze(output, tokenizer, pair, b1, policy, cohort, sources, audit, config):
    identity = {"models": pair, "tokenizer": tokenizer_metadata(tokenizer, pair), "model_pair_config_sha256": sha256(MODEL_CONFIG)}
    generation = {}
    bundles = {split: {} for split in ("train", "validation")}
    for name, parts in cohort.items():
        for split, rows in parts.items():
            directory = output / split / name
            meta = {"dataset_name": name, "dataset_version": "b1-v1", "profile": "b5a1", "max_sequence_tokens": b1["max_sequence_tokens"],
                    "source": {"type": "b5a1_frozen_sources", **sources[name]}, "tokenizer": identity["tokenizer"],
                    "model_pair_config_sha256": identity["model_pair_config_sha256"], "config_sha256": sha256(config)}
            frozen = write_dataset(directory, rows, meta, tokenizer)
            verify_dataset(directory, tokenizer)
            _, loaded_manifest, loaded_rows = load_rows(directory, split, False)
            if loaded_manifest["artifact"] != frozen["artifact"] or loaded_rows != rows:
                raise ValueError("The existing sensitivity loader changed the frozen dataset")
            manifest = directory / "manifest.json"
            bundles[split][name] = {"manifest": manifest.relative_to(output).as_posix(), "manifest_sha256": sha256(manifest),
                                    "payload_sha256": frozen["artifact"]["sha256"], **audit[name]["selected"][split]}
        rows = parts["validation"]
        path = output / "generation" / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        if any(r["context_tokens"] > pair["context_limit"] + TOKEN_TOLERANCE or
               (name != "retrieval" and r["reference_response"] in r["prompt"]) for r in rows):
            raise ValueError(f"Invalid generation prefix or sequence budget: {name}")
        records = write_generation(path, name, rows)
        loaded = read_examples(tokenizer, path, split="validation")
        if (len(loaded) != len(rows) or [record["sample_id"] for record in loaded] != [r["sample_id"] for r in rows]
                or any(g["prompt"] != r["prompt"] for g, r in zip(records, rows))):
            raise ValueError("Member A generation loader changed the frozen cohort")
        generation[name] = {"path": path.relative_to(output).as_posix(), "sha256": sha256(path), "examples": len(rows),
                            "validation_manifest_sha256": bundles["validation"][name]["manifest_sha256"],
                            "max_new_tokens": policy["generation_tokens"][name]}
    for split, items in bundles.items():
        write_json(output / f"{split}.json", {"split": split, **identity, "datasets": items})
    write_json(output / "member-a.json", {"split": "validation", **identity, "datasets": generation})
    write_json(output / "audit.json", {"policy": policy, "datasets": audit, "sources": sources,
                                      "historical_b4_training_sha256": sha256(B4_TRAIN), "historical_b4_validation_sha256": sha256(B4_VALIDATION),
                                      "reserved_test_payload_rows_decoded": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pg19-source", type=Path, required=True, help="Pinned PG-19 directory with split lists and validation books")
    parser.add_argument("--historical-retrieval", type=Path, default=ROOT / "data/generated/b2a-historical-v3")
    parser.add_argument("--config", type=Path, default=POLICY)
    parser.add_argument("--training-positions", type=int, nargs=3, metavar=("RETRIEVAL", "PG19", "ULTRACHAT"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    policy = json_file(args.config)
    if args.training_positions:
        policy["training_positions"] = dict(zip(WORKLOADS, args.training_positions))
    if min(args.workers, *policy["training_positions"].values(), *policy["validation_groups"].values()) < 1:
        parser.error("Worker count and selection budgets must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer, pair = prepare_models(offline=True)
    tokenizer.model_max_length = 1000000000
    b1, cohort, sources, audit = initialize(args, policy, tokenizer, pair)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".b5a1-", dir=args.output.parent) as work:
        stage = Path(work) / "cohort"
        stage.mkdir()
        freeze(stage, tokenizer, pair, b1, policy, cohort, sources, audit, args.config)
        stage.rename(args.output)
    print(f"Frozen B5-A1 datasets at {args.output}", flush=True)


if __name__ == "__main__":
    main()
