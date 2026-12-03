import json
import re
from collections import defaultdict
import pytest

from data.generate_retrieval import FIXED_SUFFIX_PADDING_PHRASE, PILOT_CELLS, SPLIT_SEEDS, generate_family
from models.prepare_models import MODEL_CONFIG, snapshot_path


@pytest.fixture(scope="module")
def legacy_tokenizer():
    transformers = pytest.importorskip("transformers")
    settings = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    snapshot = snapshot_path(settings["target"])
    if not (snapshot / "tokenizer.json").is_file():
        pytest.skip("pinned tokenizer is not cached")
    return transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)


@pytest.fixture(scope="module")
def rows(legacy_tokenizer):
    return [row for split, seeds in SPLIT_SEEDS.items()
            for row in generate_family(legacy_tokenizer, split, seeds[0], PILOT_CELLS)]


def test_answers_are_value_bearing_hex_strings(rows):
    assert rows
    for row in rows:
        assert row["answer_format"] == "six_hex_characters"
        assert re.fullmatch(r"[0-9A-F]{6}", row["reference_answer"])
        assert row["reference_answer"] in row["prompt"]
        assert row["evidence_text"] in row["prompt"]
        assert row["control_replacement"] not in row["evidence_text"]


def test_position_control_preserves_record_location_and_length(rows, legacy_tokenizer):
    for row in rows:
        prompt = row["prompt"]
        control = prompt.replace(row["evidence_text"], row["control_replacement"], 1)
        evidence_index = prompt.find(row["evidence_text"])
        assert evidence_index >= 0
        assert control.find(row["control_replacement"], evidence_index) == evidence_index
        prompt_tokens = legacy_tokenizer.encode(prompt, add_special_tokens=False)
        control_tokens = legacy_tokenizer.encode(control, add_special_tokens=False)
        assert abs(len(prompt_tokens) - len(control_tokens)) <= 1


def test_recent_suffix_is_identical_within_each_family(rows, legacy_tokenizer):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["pair_id"]].append(row)
    for family_rows in by_family.values():
        suffixes = {
            tuple(legacy_tokenizer.encode(row["prompt"], add_special_tokens=False)[-128:])
            for row in family_rows
        }
        assert len(suffixes) == 1
        repetitions = {row["fixed_suffix_padding_repetitions"] for row in family_rows}
        assert len(repetitions) == 1
        assert all(FIXED_SUFFIX_PADDING_PHRASE in row["prompt"] for row in family_rows)
