"""Regression checks for the combined B5 scoring path and resumable publication."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.sensitivity_scoring import Prediction, compare_logp, teacher_metrics
from data.dataset_manifest import sha256
from distillation import b5a2_supervision as scorer
from distillation.b5a2_finalize import strata
from distillation.supervision_cache import publish_shard
from distillation.supervision_sources import DEFAULT_WINDOW


def source(length):
    return {"dataset_name": "pg19", "sample_id": "p0", "group_id": "book1", "pair_id": "book1", "split": "train",
            "context_tokens": length, "prompt": "P", "reference_response": "R", "response_token_ids": [1, 2],
            "supervision_start": length, "supervision_end": length + 2, "target_dependency_distance": None}


class Tokenizer:
    def __init__(self, length):
        self.length = length

    def encode(self, text, *, add_special_tokens):
        return [3] * self.length + ([1, 2] if text == "PR" else [])


@pytest.mark.parametrize("length", [32, 600])
def test_one_full_forward_supplies_both_cache_and_entropy_with_preserved_positions(monkeypatch, length):
    monkeypatch.setattr(scorer, "VOCAB", 4)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    full = torch.tensor([[0., 5., 2., 0.], [0., 1., 5., 0.]])
    local = torch.tensor([[0., 2., 3., 0.], [0., 1., 2., 0.]])
    calls = []

    def logits(model, inputs, device):
        prediction, = inputs
        calls.append(prediction)
        return (local if prediction.first_position else full,)

    monkeypatch.setattr(scorer, "logits_for", logits)
    runtime = SimpleNamespace(tokenizer=Tokenizer(length), model=None, device="cpu")
    row, values, _, _ = scorer.score_example(runtime, source(length), True)
    assert calls[0] == Prediction((3,) * length, (1, 2))
    assert calls[1:] == ([Prediction((3,) * 512, (1, 2), length - 512)] if length > 512 else [])
    full_logp = full.log_softmax(-1)
    local_logp = (local if length > 512 else full).log_softmax(-1)
    np.testing.assert_array_equal(values, full_logp.numpy())
    assert row["teacher_entropy"] == teacher_metrics(full_logp, [1, 2])["teacher_entropy"]
    assert row["local"][DEFAULT_WINDOW]["kl"] == compare_logp(full_logp, local_logp, [1, 2])["kl"]
    assert row["prediction_positions"] == [length, length + 1]
    assert strata([row])["workload/pg19"]["raw_sensitivity"]["positions"] == 2


def test_partitions_are_deterministic_and_disjoint():
    tasks = [{"id": i, "split": "train" if i < 11 else "validation", "dataset": "pg19" if i % 2 else "retrieval",
              "input_tokens": 120 * (i + 1), "positions": i + 1} for i in range(24)]
    partitions = scorer.partition(tasks, 2)
    assert partitions == scorer.partition(list(reversed(tasks)), 2)
    assert not set(partitions[0]) & set(partitions[1])
    assert sorted(sum(partitions, [])) == list(range(24))


def test_recovery_checks_already_committed_cache_before_reusing(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer, "VOCAB", 4)
    meta = {"dataset_manifest_sha256": "manifest"}
    monkeypatch.setattr(scorer, "score_metadata", lambda *_: meta)
    cache = tmp_path / "cache"
    (cache / "shards").mkdir(parents=True)
    original = source(32)
    _, row = scorer.prepared_record(Tokenizer(32), original)
    values = np.full((2, 4), -np.log(4), dtype=np.float32)
    row.update(teacher_metrics(torch.from_numpy(values), [1, 2]))
    row["local"][DEFAULT_WINDOW] = {"kl": [0., 0.], "identical_input": True}
    index = {"split": "train", "dataset": "pg19", "cache_number": 0}
    assert scorer.stored(tmp_path, {}, index, original) is None
    record = scorer.cache_record(original, row, meta, 0)
    publish_shard(cache, record, values, {"score": row})
    assert scorer.stored(tmp_path, {}, index, original)["score"] == row
    blob = cache / "shards/000000/logp.npy"
    with Path(blob).open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="corrupted supervision shard"):
        scorer.stored(tmp_path, {}, index, original)


def test_historical_training_reader_skips_reserved_rows_before_decoding(tmp_path):
    payload = tmp_path / "examples.jsonl"
    payload.write_bytes(b'{"split":"test","payload": malformed}\n{"split":"train","sample_id":"p0"}\n')
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"artifact": {"path": payload.name, "sha256": sha256(payload)}}), encoding="utf-8")
    assert scorer.historical_training_row(manifest, sha256(manifest), "p0")["split"] == "train"
