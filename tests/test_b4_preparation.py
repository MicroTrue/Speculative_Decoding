"""Integrity checks for full passes and independent validation inputs."""

from types import SimpleNamespace

import pytest

from data.dataset_manifest import read_split, sha256
from distillation.kd_training import TrainingSettings
from distillation.prepare_b4a import interleave
from distillation.prepare_b4_validation import assert_independent, generation_record
from distillation.supervision_sources import write_json
from distillation.train_cached_kd import frozen_orders


def test_interleaving_preserves_exposure_and_mixes_every_window():
    rows = [{"dataset": data, "positions": [1] * n} for data, n in
            [("retrieval", 3)] * 6 + [("pg19", 64)] * 3 + [("ultrachat", 48)] * 3]
    indices = list(range(len(rows)))
    order = interleave(rows, indices, 4)
    assert order == interleave(rows, indices, 4)
    assert sorted(order) == indices
    for offset in range(0, len(order), 4):
        assert {rows[i]["dataset"] for i in order[offset:offset + 4]} == {"retrieval", "pg19", "ultrachat"}
    with pytest.raises(ValueError, match="cannot fill"):
        interleave(rows, indices[:-1] + [0], 4)


def test_frozen_orders_require_exact_cohort_and_complete_passes(tmp_path):
    cohort = tmp_path / "cohort.json"
    report = tmp_path / "order.json"
    write_json(cohort, {"rows": ["a", "b", "c"]})
    dataset = SimpleNamespace(index=[{"sample_id": name} for name in ("a", "b", "c")])
    settings = TrainingSettings(4, accumulation_steps=2)
    orders = [[1, 0, 2], [0, 1, 2]]
    plan = {"cohort_sha256": sha256(cohort), "sample_ids": ["a", "b", "c"], "orders": orders,
            "seed": settings.seed, "microbatch_size": 1, "accumulation_steps": 2}
    write_json(report, plan)
    assert frozen_orders(report, cohort, dataset, settings) == orders
    with pytest.raises(ValueError, match="complete-pass"):
        frozen_orders(report, cohort, dataset, TrainingSettings(5, accumulation_steps=2))
    write_json(report, {**plan, "orders": [[0, 1, 1], [0, 1, 2]]})
    with pytest.raises(ValueError, match="Frozen order"):
        frozen_orders(report, cohort, dataset, settings)


def test_validation_excludes_test_payload_and_reference_text(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_bytes(b'{"split":"test","payload": invalid}\n{"split":"validation","sample_id":"v"}\n')
    assert list(read_split(path, "validation")) == [{"split": "validation", "sample_id": "v"}]
    row = {"sample_id": "v", "split": "validation", "group_id": "book-other", "pair_id": "book-other",
           "dataset_name": "pg19", "prompt": "prefix", "prompt_format": "raw_text", "context_tokens": 8,
           "reference_response": "continuation"}
    assert assert_independent("pg19", [row], {"book-train"}) == {"book-other"}
    with pytest.raises(ValueError, match="overlap"):
        assert_independent("pg19", [row], {"book-other"})
    inference = generation_record("pg19", row)
    assert inference["prompt"] == "prefix" and "reference_response" not in inference
