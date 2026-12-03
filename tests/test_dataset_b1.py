import json

import pytest

from data.dataset_manifest import DatasetAudit, verify_dataset, write_dataset
from data.generate_retrieval import PILOT_CELLS
from data.natural_workloads import assistant_turns, pg19_rows, ultrachat_rows
from data.prepare_b1 import CONFIG, pg19_source, retrieval_cells, retrieval_rows, source_rows
from models.prepare_models import MODEL_CONFIG, snapshot_path


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    models = json.loads(MODEL_CONFIG.read_text())
    path = snapshot_path(models["target"])
    if not (path / "tokenizer.json").exists():
        pytest.skip("The pinned project tokenizer is required")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def test_retrieval_grid_and_controls(tokenizer):
    settings = json.loads(CONFIG.read_text())["retrieval"]
    assert retrieval_cells(settings, "legacy") == PILOT_CELLS
    assert (1024, 1024) not in retrieval_cells(settings, "grid")
    assert (8192, 1024) in retrieval_cells(settings, "grid")
    cells = [(1024, 128), (2048, 128), (2048, 512)]
    rows = list(retrieval_rows(tokenizer, settings, 1, cells))
    assert rows == list(retrieval_rows(tokenizer, settings, 1, cells))
    assert len({row["group_id"] for row in rows}) == 1
    assert len({row["reference_answer"] for row in rows}) == 1
    assert len({tuple(tokenizer.encode(row["prompt"], add_special_tokens=False)[-128:]) for row in rows}) == 1
    for row in rows:
        relevant = row["replacement_controls"]["evidence"]
        irrelevant = row["replacement_controls"]["irrelevant"]
        assert relevant["replacement_value"] == irrelevant["replacement_value"]
        assert relevant["span_end"] - relevant["span_start"] == irrelevant["span_end"] - irrelevant["span_start"]
        assert row["context_tokens"] - row["evidence_position"] == row["dependency_distance"]
    with pytest.raises(ValueError, match="overlap"):
        list(retrieval_rows(tokenizer, {**settings, "seed_start": 2019}, 1, cells))


def make_pg(settings):
    return {
        split: [{"book_id": i + 1, "text": (f"Book {i + 1}. Another plain sentence follows. " * 1000)}]
        for i, split in enumerate(settings)
    }


def test_pg19_frozen_round_trip(tmp_path, tokenizer):
    from evaluation.benchmark import read_examples

    settings = {"context_lengths": [64], "response_lengths": [16], "generation_budget": 32,
                "seed": 42, "max_examples_per_book": 2}
    counts = {"train": 2, "validation": 2, "test": 2}
    source = make_pg(counts)
    rows = list(pg19_rows(tokenizer, source.__getitem__, settings, counts, 512))
    assert rows == list(pg19_rows(tokenizer, source.__getitem__, settings, counts, 512))
    for row in rows:
        context = tokenizer.encode(row["prompt"], add_special_tokens=False)
        book = tokenizer.encode(source[row["split"]][0]["text"], add_special_tokens=False)
        assert context + row["response_token_ids"] == book[row["book_token_start"]:row["book_token_end"]]
        assert row["context_tokens"] == 64 and row["response_tokens"] == 16
        assert row["generation_budget"] == 32
    for split in counts:
        first, second = [row for row in rows if row["split"] == split]
        assert first["book_token_end"] <= second["book_token_start"]
    path = tmp_path / "pg19"
    manifest = write_dataset(path, rows, {"dataset_name": "pg19", "max_sequence_tokens": 512}, tokenizer)
    assert verify_dataset(path, tokenizer) == manifest
    heldout = read_examples(tokenizer, path / "examples.jsonl", split="test")
    assert [row["prompt"] for row in heldout] == [row["prompt"] for row in rows if row["split"] == "test"]
    assert manifest["splits"]["test"]["supervised_tokens"] == 32
    with pytest.raises(FileExistsError):
        write_dataset(path, rows, {}, tokenizer)
    audit = DatasetAudit("pg19", 512)
    audit.add(rows[0], 1)
    with pytest.raises(ValueError, match="across splits"):
        audit.add({**rows[0], "sample_id": "another", "split": "test"}, 1)
    with pytest.raises(ValueError, match="supervision"):
        DatasetAudit("pg19", 512).add({**rows[0], "supervision_end": 999}, 1)
    with (path / "examples.jsonl").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="hash"):
        verify_dataset(path, tokenizer)


def test_pg19_official_cache_split_isolation(tmp_path):
    settings = json.loads(CONFIG.read_text())["pg19"]
    root = tmp_path / "deepmind--pg19" / settings["revision"]
    root.mkdir(parents=True)
    for i, split in enumerate(settings["source_splits"]):
        (root / split).mkdir()
        (root / f"{split}_files.txt").write_text(f"{split}/{i + 1}.txt\n", encoding="utf-8")
        (root / split / f"{i + 1}.txt").write_text(f"Fixture book {i + 1}", encoding="utf-8")
    read, manifest = pg19_source(settings, tmp_path, offline=True)
    assert list(read("validation")) == [{"book_id": 2, "text": "Fixture book 2"}]
    assert manifest["split_lists"]["validation"]["books"] == 1
    (root / "test_files.txt").write_text("test/2.txt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than once"):
        pg19_source(settings, tmp_path, offline=True)


def convo(i):
    return {"prompt_id": str(i), "messages": [
        {"role": "user", "content": f"Fixture question {i}. " + "Brief text. " * 12},
        {"role": "assistant", "content": f"Selected answer for fixture {i}."},
        {"role": "user", "content": "Please give another answer."},
        {"role": "assistant", "content": f"A distinct follow-up for {i}."},
    ]}


def test_ultrachat_turn_selection_and_heldout(tmp_path, tokenizer):
    settings = {"context_ranges": [[1, 512]], "response_caps": [128], "generation_budget": 64, "seed": 42}
    counts = {"train": 2, "validation": 2, "test": 2}
    upstream = {
        "train_sft": [convo(i) for i in range(45, 105)],
        "test_sft": [convo(i) for i in range(50)],
    }
    source = {}
    for split, records in upstream.items():
        path = tmp_path / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        source[split] = [path]
    read = source_rows(source, fixture=True)
    rows = list(ultrachat_rows(tokenizer, read, settings, counts, 512))
    assert rows == list(ultrachat_rows(tokenizer, read, settings, counts, 512))
    assert len(rows) == len({row["group_id"] for row in rows}) == 6
    assert all(int(row["source_id"]) >= 50 for row in rows if row["split"] == "train")
    for row in rows:
        assert row["reference_response"] not in row["prompt"]
        assert row["prompt_format"] == "chat_formatted"
        assert row["supervision_start"] == row["context_tokens"]
    turns = list(assistant_turns(tokenizer, convo(99), 512, [[1, 512]], [128]))
    assert [turn[1] for turn in turns] == [1, 3]
    assert "Selected answer for fixture 99." in turns[1][2]
    assert "A distinct follow-up for 99." not in turns[1][2]
    malformed = {"messages": [{"role": "user", "content": "question"}]}
    assert list(assistant_turns(tokenizer, malformed, 512, [[1, 512]], [128])) == []
