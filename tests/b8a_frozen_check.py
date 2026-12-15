"""Optional local B5 integrity check. Reads training and validation only."""
from collections import defaultdict
from pathlib import Path
import json
import gzip
import hashlib
import csv
import numpy as np
from tokenizers import Tokenizer


def check():
    source = Path("data/processed/b5a1")
    config = Path("configs/b5/training")
    revision = json.loads(Path("configs/model-pair.json").read_text())["target"]["revision"]
    tokenizer = Tokenizer.from_file(str(Path("hf_cache/models--Qwen--Qwen2.5-3B-Instruct/snapshots") / revision / "tokenizer.json"))
    seen = set()
    groups = {}
    ids = {}
    train = {}
    mismatches = defaultdict(int)
    for split in ("train", "validation"):
        groups[split] = set()
        count = tokens = 0
        for workload in ("retrieval", "pg19", "ultrachat"):
            path = source / split / workload / "examples.jsonl"
            for line in path.read_text(encoding="utf8").splitlines():
                r = json.loads(line)
                assert r["split"] == split and r["dataset_name"] == workload
                assert r["sample_id"] not in ids and r["prompt"] not in seen
                seen.add(r["prompt"])
                ids[r["sample_id"]] = split
                groups[split].add((workload, r["group_id"]))
                prompt = tokenizer.encode(r["prompt"], add_special_tokens=False).ids
                labels = r["response_token_ids"]
                assert len(prompt) == r["supervision_start"] == r["context_tokens"]
                assert len(labels) == r["response_tokens"] == r["supervision_end"] - len(prompt)
                if workload != "pg19":
                    assert r["prompt"].endswith("<|im_start|>assistant\n")
                if tokenizer.encode(r["reference_response"], add_special_tokens=False).ids != labels:
                    mismatches[workload] += 1
                if split == "train":
                    train[r["sample_id"]] = r
                count += 1
                tokens += len(labels)
        print(split, count, tokens, len(groups[split]), flush=True)
    assert not groups["train"] & groups["validation"]
    print("separately encoded label mismatches", dict(mismatches))
    rows = json.loads((config / "cohort.json").read_text())["rows"]
    w = np.load(config / "primary-weights.npz")
    cells = defaultdict(list)
    offset = 0
    for r in rows:
        original = train.pop(r["sample_id"])
        assert r["positions"] == list(range(original["supervision_start"], original["supervision_end"]))
        assert r["reference_ids"] == original["response_token_ids"]
        end = offset + len(r["positions"])
        cells[r["dataset"], str(r["context_category"])].extend(range(offset, end))
        offset = end
    assert not train and all(w[k].shape == (offset,) for k in w.files)
    assert np.all(w["M2"] == 1) and np.all((w["M3"] >= 1) & (w["M3"] <= 2))
    for ix in cells.values():
        assert np.array_equal(np.sort(w["M3"][ix]), np.sort(w["M3-Random"][ix]))
    masses = {k: float(np.sum(w[k]-1, dtype=np.float64)) for k in w.files}
    assert np.isclose(masses["M3"], masses["M-Entropy"], atol=1e-4, rtol=1e-7)
    print("strata", len(cells), "masses", masses)
    windows = json.loads((config / "windows.json").read_text())["interleaved"]["windows"]
    offsets = np.cumsum([0]+[len(r["positions"]) for r in rows])
    for n in (1, 2, 3):
        assert sorted(i for win in windows if win["pass"] == n for i in win["indices"]) == list(range(len(rows)))
    for method in w.files:
        weights = w[method]
        mass = np.add.reduceat(weights, offsets[:-1])
        shares = defaultdict(float)
        for win in windows:
            ix = win["indices"]
            denom = mass[ix].sum()
            assert np.isclose(denom, win["weight_denominators_fp32"]["1.0"][method], rtol=1e-6)
            for i in ix:
                shares[rows[i]["dataset"]] += float(mass[i]/denom)/len(windows)
        print(method, "mean window share", dict(shares))
    raw = Path("results/raw/b5a2")
    spec = raw / "cache/spec.json"
    manifest = json.loads((raw / "cache/manifest.json").read_text())
    assert hashlib.sha256(spec.read_bytes()).hexdigest() == manifest["spec_sha256"]
    cache = json.loads(spec.read_text())["examples"]
    assert len(cache) == len(manifest["shards"]) == len(rows)
    for a, b in zip(cache, rows):
        assert a["split"] == "train"
        assert all(a[k] == b[k] for k in ("sample_id", "positions", "reference_ids", "dataset", "group_id"))
    for name, k in (("M3", "sensitivity"), ("M-Entropy", "teacher_entropy")):
        feature = np.concatenate([a[k] for a in cache])
        scaled = np.clip(feature / np.quantile(feature, .95), 0, 1)
        alpha = 1 if name == "M3" else masses["M3"] / scaled.sum()
        np.testing.assert_allclose(1 + alpha*scaled, w[name], atol=1e-7, rtol=0)
    protocol = json.loads((config / "validation.json").read_text())
    scores = {}
    for file in (raw / "scores/validation").glob("*/rows.jsonl"):
        for line in file.read_text().splitlines():
            r = json.loads(line)
            scores[r["sample_id"]] = r
    totals = defaultdict(list)
    seen = set()
    with gzip.open("results/raw/b5bc/alignment/rows.jsonl.gz") as data:
        for line in data:
            row = json.loads(line)
            model = row["method"] + ("@" + str(row["passes"]) if row["passes"] else "")
            key = model, row["sample_id"]
            assert key not in seen
            seen.add(key)
            r = scores[row["sample_id"]]
            assert r["reference_token_ids"] == row["reference_ids"] and r["prediction_positions"] == row["positions"]
            edges = protocol["raw_training_quintile_edges"][row["dataset"]]
            q = [1+sum(x>t for t in edges) for x in r["local"]["512_preserved"]["kl"]]
            assert q == row["quintile"]
            for metric in ("kl", "tv", "top1", "teacher_top1_probability", "reference_top1"):
                assert len(row[metric]) == len(q)
                totals[model, metric].extend(row[metric])
    with open("results/summaries/b5bc/absolute-metrics.csv", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["stratum"] == "all":
                values = totals[row["comparison_or_model"], row["metric"]]
                assert len(values) == int(row["positions"])
                assert abs(np.mean(values)-float(row["token_weighted"])) < 1e-10
    print("alignment records",len(seen),"metric vectors",len(totals))


if __name__ == "__main__":
    check()
