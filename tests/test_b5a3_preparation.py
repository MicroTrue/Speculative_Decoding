"""Test the scaled window recipe and the preregistered paired analysis path."""

from collections import Counter

import numpy as np
import pytest

from distillation.kd_training import epoch_order
from distillation.prepare_b5a3 import quantile_edges, scaled_interleave, smoke_order, weight_configs
from evaluation.b4c_statistics import METRICS
from evaluation.b5_validation import collect, stratify


def test_scaled_interleaving_preserves_all_examples_and_maximizes_mixed_windows():
    rows = [{"dataset": name} for name, count in [("retrieval", 915), ("pg19", 82), ("ultrachat", 83)]
            for _ in range(count)]
    ids = list(range(len(rows)))
    for epoch in range(3):
        raw = epoch_order(ids, 42, epoch)
        order = scaled_interleave(rows, raw, 10)
        assert sorted(order) == ids
        assert order == scaled_interleave(rows, raw, 10)
        recipes = Counter(tuple(sorted({rows[i]["dataset"] for i in order[j:j + 10]})) for j in range(0, len(rows), 10))
        assert recipes == {("pg19", "retrieval", "ultrachat"): 57, ("pg19", "retrieval"): 25, ("retrieval", "ultrachat"): 26}


def test_stress_window_preserves_full_order_and_contains_all_longest_workloads():
    rows = [{"dataset": name, "positions": [i + 5]} for i, name in enumerate(["retrieval"] * 10 + ["pg19", "ultrachat"])]
    original = list(range(len(rows)))
    orders = smoke_order(rows, {"orders": [original, original, original]})
    assert {9, 10, 11} <= set(orders[0][:10])
    assert sorted(orders[0]) == original
    assert orders[1:] == [original, original]


def test_b5_weights_and_frozen_tie_policy():
    configs = weight_configs()
    assert set(configs) == {"M2", "M3", "M3-Random", "M-Entropy"}
    assert configs["M3"].alpha == configs["M3-Random"].alpha == 1.0
    assert configs["M-Entropy"].match_added_mass and configs["M-Entropy"].alpha is None
    raw = np.array([0, 0, 1, 2] * 3)
    names = np.repeat(["retrieval", "pg19", "ultrachat"], 4)
    edges = quantile_edges(raw, names)
    assert set(edges) == {"retrieval", "pg19", "ultrachat"}
    assert np.searchsorted(edges["ultrachat"], 0, side="left") == 0


def make_sample(dataset, sample):
    return {"dataset": dataset, "sample_id": sample, "group_id": sample, "context_category": "4096" if dataset == "pg19" else "128–512",
            "input_context_tokens": 4096, "distance_category": None, "teacher_all_correct": False,
            "validation_manifest_sha256": "x", "positions": [4096], "reference_ids": [33],
            "raw_sensitivity": [0.1], "quintile": [3]}


def test_b5_alignment_rejects_unpaired_or_duplicate_samples():
    samples = [make_sample("pg19", "book"), make_sample("ultrachat", "chat")]
    known = {("M0", 0): None, ("M2", 3): "adapter"}
    observed = [{**s, "method": m, "passes": p, "checkpoint_sha256": h, **{k: [0.1] for k in METRICS}}
                for (m, p), h in known.items() for s in samples]
    assert collect(samples, reversed(observed), known)["M2", 3].shape == (2, len(METRICS))
    with pytest.raises(ValueError, match="duplicated"):
        collect(samples, [*observed, observed[0]], known)
    with pytest.raises(ValueError, match="coordinates"):
        collect(samples, [{**observed[0], "reference_ids": [34]}, *observed[1:]], known)
    assert len(stratify(samples)["natural-text/pg19-plus-ultrachat"]) == 2
