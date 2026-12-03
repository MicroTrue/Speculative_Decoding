import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

from data.generate_retrieval import FIXED_SUFFIX_PADDING_PHRASE
from models.prepare_models import ROOT, snapshot_path


DATA_DIR = ROOT / "data/generated/paired-retrieval"
MODEL_CONFIG = ROOT / "configs/model-pair.json"


def _generated_rows():
    path = DATA_DIR / "paired-retrieval.jsonl"
    if not path.is_file():
        pytest.skip("generated retrieval pilot is not available")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_answers_are_value_bearing_hex_strings():
    rows = _generated_rows()
    assert rows
    for row in rows:
        assert row["answer_format"] == "six_hex_characters"
        assert re.fullmatch(r"[0-9A-F]{6}", row["reference_answer"])
        assert row["reference_answer"] in row["prompt"]
        assert row["evidence_text"] in row["prompt"]
        assert row["control_replacement"] not in row["evidence_text"]


def test_position_control_preserves_record_location_and_length():
    rows = _generated_rows()
    try:
        from transformers import AutoTokenizer
    except ImportError:
        pytest.skip("transformers is not installed")
    settings = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    snapshot = snapshot_path(settings["target"])
    if not (snapshot / "tokenizer.json").is_file():
        pytest.skip("pinned tokenizer is not cached")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    for row in rows:
        prompt = row["prompt"]
        control = prompt.replace(row["evidence_text"], row["control_replacement"], 1)
        evidence_index = prompt.find(row["evidence_text"])
        assert evidence_index >= 0
        assert control.find(row["control_replacement"], evidence_index) == evidence_index
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        control_tokens = tokenizer.encode(control, add_special_tokens=False)
        assert abs(len(prompt_tokens) - len(control_tokens)) <= 1


def test_recent_suffix_is_identical_within_each_family():
    rows = _generated_rows()
    try:
        from transformers import AutoTokenizer
    except ImportError:
        pytest.skip("transformers is not installed")
    settings = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    snapshot = snapshot_path(settings["target"])
    if not (snapshot / "tokenizer.json").is_file():
        pytest.skip("pinned tokenizer is not cached")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["pair_id"]].append(row)
    for family_rows in by_family.values():
        suffixes = {
            tuple(tokenizer.encode(row["prompt"], add_special_tokens=False)[-128:])
            for row in family_rows
        }
        assert len(suffixes) == 1
        repetitions = {row["fixed_suffix_padding_repetitions"] for row in family_rows}
        assert len(repetitions) == 1
        assert all(FIXED_SUFFIX_PADDING_PHRASE in row["prompt"] for row in family_rows)
